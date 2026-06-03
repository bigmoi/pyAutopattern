from torch_geometric.nn import GCNConv, GATConv
import torch
import torch.nn as nn  # <--- [修改] 需要 nn.Linear 和 nn.Sequential
import torch.nn.functional as F
import pytorch_lightning as pl
from .CvaeModel import CVAEModel 
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os
import numpy as np
import networkx as nx
from matplotlib.patches import Rectangle
import json 

class GnnOptModel(pl.LightningModule):
    def __init__(self, vae_path, in_channels, hidden_channels, out_channels, model_type='GCN',
                 lr=1e-3, lambda_latent=1.0, lambda_recon=1.0, 
                 lambda_size=1.0,  # <--- [修改] 新增尺寸损失权重
                 vae_config=None):
        super(GnnOptModel, self).__init__()

        self.save_hyperparameters()
        self.model_type = model_type
        self.in_channels = in_channels 
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.lr = lr
        self.lambda_latent = lambda_latent
        self.lambda_recon = lambda_recon
        self.lambda_size = lambda_size # <--- [修改] 保存权重

        if model_type == 'GCN':
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            self.conv3 = GCNConv(hidden_channels, out_channels)
        elif model_type == 'GAT':
            self.conv1 = GATConv(in_channels, hidden_channels)
            self.conv2 = GATConv(hidden_channels, out_channels) 
        
        # <--- [修改] 新增 Size Head (尺寸预测分支)
        # 这是一个 MLP，从 GNN 提取的隐藏特征 (hidden_channels)并拼接条件向量
        #  映射到 [Width, Height] (2维)
       
        self.size_head = nn.Sequential(
            nn.Linear(hidden_channels + vae_config["hidden_size"], hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1), # 输出预测的 缩放比例
        )

        # Load VAE and freeze it
        self.vae = CVAEModel.load_from_checkpoint(vae_path, map_location='cpu', model_config=vae_config)
        self.vae.freeze() 
        self.vae.eval() 
        if self.training:
           self.init_weights()

    def init_weights(self):
        nn.init.zeros_(self.conv3.lin.weight) # PyTorch GCNConv 内部通常是 lin 线性层
        if self.conv3.bias is not None:
            nn.init.zeros_(self.conv3.bias)
    def forward(self, x, edge_index, y_cond=None):
        """
        GNN Forward Pass
        x: [N, in_channels]
        edge_index: [2, E]
        
        [修改说明] 现在返回 tuple: (z_refined, pred_size)
        """
        pred_size = None # 初始化
        
        if self.model_type == 'GCN':
            # --- Backbone (提取共享特征) ---
            residual1 = x
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            if x.shape == residual1.shape: #第一次跳跃连接
                 x = x + residual1
            residual2 = x
            x = self.conv2(x, edge_index)

            if x.shape == residual2.shape:   #第二次跳跃连接
                x_for_shape = x + residual2
            # --- Branch 1: Size Prediction (尺寸分支) --- # <--- [修改]
            # 注意：额外加入条件向量 y_cond 并使用detach后的特征，防止梯度回传到主干
            pred_size = self.size_head(torch.cat([x_for_shape.detach(), y_cond], dim=-1))  # 预测尺寸 [N, 2]
             
            # --- Branch 2: Shape Refinement (形状分支) ---
            # 继续通过 conv3 映射到潜在空间维度            
            z_refined = self.conv3(x_for_shape, edge_index)

            if z_refined.shape == residual1.shape:  # 第三次跳跃连接
                z_refined = z_refined + residual1

        elif self.model_type == 'GAT':
            # --- Backbone ---
            x = self.conv1(x, edge_index)
            x = F.elu(x) 
            # 这里的 x 是 hidden_channels 维度
            
            # --- Branch 1: Size Prediction --- # <--- [修改]
            pred_size = self.size_head(x)
            
            # --- Branch 2: Shape Refinement ---
            z_refined = self.conv2(x, edge_index)
            raise NotImplementedError("GAT model does not support shape refinement branch yet.")
        
        return z_refined, pred_size # <--- [修改] 返回两个结果

    def training_step(self, batch, batch_idx):
        # 1. Prepare Data
        if isinstance(batch, dict):
            x_img = batch['features'].squeeze(0)      # [N, 1, 128, 128]
            edge_index = batch['edges'].squeeze(0)    # [2, E]
            
            # <--- [修改] 获取真实尺寸 Target
            #  DataLoader 需要在 batch 中提供'size' 字段
            # target_size 应该是归一化后的 tensor，形状 [N, 2]
            raw_size = batch.get('size', torch.zeros(x_img.size(0), 2).to(x_img.device)).squeeze(0)
            target_size = torch.log1p(raw_size)

            cond = batch['cond']
            label_ids = cond['labelid'].squeeze(0)    # [N]
            lpe = cond['LPE'].squeeze(0)              # [N, LPE_dim]
            cond_struct = cond['cond_struct'].squeeze(0) # [N, Struct_dim]
        else:
            x_img = batch.x
            edge_index = batch.edge_index
            target_size = getattr(batch, 'size', torch.zeros(x_img.size(0), 2).to(x_img.device)) # <--- [修改] PyG DataBatch
            label_ids = batch.y
            lpe = batch.LPE
            cond_struct = batch.cond_struct
        
        # 2. Get VAE Embeddings
        with torch.no_grad():
            y_cond = self.vae.condiemb(label_ids, lpe, cond_struct)
            posterior_gt = self.vae.encode(x_img, y_cond)
            posterior_ge = self.vae.make_prior(y_cond)
            z_gt = posterior_gt.mode()
            z_input = posterior_ge.mode()
            
        # 3. GNN Forward (Refinement + Size Prediction)
        z_refined, pred_size = self(z_input, edge_index,y_cond) # <--- [修改] 加入尺寸预测和条件
        
        # 4. Reconstruction
        x_recon = self.vae.decode(z_refined, y_cond)
        
        # 5. Calculate Losses
        
        # Loss 1: Latent Vector Correction
        loss_latent = F.mse_loss(z_refined, z_gt)
        
        # Loss 2: Reconstruction MSE
        loss_recon = F.mse_loss(x_recon, x_img)

        # Loss 3: Size Regression MSE  <--- [修改] 新增
        # 确保 target_size 和 pred_size 类型一致
        loss_size = F.l1_loss(pred_size, target_size)
        
        # Total Loss
        loss = (self.lambda_recon * loss_recon ) + \
               (self.lambda_latent * loss_latent) + \
               (self.lambda_size * loss_size) # <---  加入尺寸损失
        
        # Logging
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=x_img.size(0))
        self.log('train/loss_recon', loss_recon, on_step=True, on_epoch=True, batch_size=x_img.size(0))
        self.log('train/loss_latent', loss_latent, on_step=True, on_epoch=True, batch_size=x_img.size(0))
        self.log('train/loss_size', loss_size, on_step=True, on_epoch=True, batch_size=x_img.size(0)) # <--- [修改] Log
        
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

  

    def test_step(self, batch, batch_idx):
        """
        Test step:
        1. Prepare data
        2. Run VAE 'Smart Sampling' (filter_generateV2) as a strong baseline
        3. Run GNN Optimization (Refinement)
        4. Calculate Losses
        """
        # 1. Prepare Data
        if isinstance(batch, dict):
            x_img = batch['features'].squeeze(0)      # [N, 1, 128, 128]
            edge_index = batch['edges'].squeeze(0)    # [2, E]
            raw_size = batch.get('size', torch.zeros(x_img.size(0), 2).to(x_img.device)).squeeze(0)
            target_size = torch.log1p(raw_size)

            cond = batch['cond']
            label_ids = cond['labelid'].squeeze(0)    # [N]
            lpe = cond['LPE'].squeeze(0)              # [N, LPE_dim]
            cond_struct = cond['cond_struct'].squeeze(0) # [N, Struct_dim]
        else:
            x_img = batch.x
            edge_index = batch.edge_index
            target_size = getattr(batch, 'size', torch.zeros(x_img.size(0), 2).to(x_img.device))
            label_ids = batch.y
            lpe = batch.LPE
            cond_struct = batch.cond_struct
            # For logging roughly if raw_size missing in DataBatch
            raw_size = torch.expm1(target_size) 
        
        # 2. VAE & Smart Generation (Baseline)
        with torch.no_grad():
            y_cond = self.vae.condiemb(label_ids, lpe, cond_struct)
            
            # Ground Truth Latent (for loss calculation)
            posterior_gt = self.vae.encode(x_img, y_cond)
            z_gt = posterior_gt.mode()
            
            posterior_ge=self.vae.make_prior(y_cond)
            z_input = posterior_ge.mode()
            
            # [Call reuse] Use VAE's filter_generateV2 for "Smart" VAE generation benchmark
            # This generates the best possible VAE sample without GNN structure refinement
            # Note: reducing 'n' slightly here to speed up testing if needed, or keep default
            x_vae_smart, z_filted = self.vae.filter_generateV2(
                label_ids, lpe, cond_struct, n=64, max_regen=20, tau=.5
            )
            
        # 3. GNN Forward
        # GNN takes the standard prior input and tries to refine it towards GT
        z_refined, pred_size = self(z_filted, edge_index, y_cond)
        
        # 4. GNN-based Reconstruction
        with torch.no_grad():
            x_gnn_recon = self.vae.decode(z_refined, y_cond)
        
        # 5. Losses
        loss_latent = F.mse_loss(z_refined, z_gt)
        loss_recon_gnn = F.mse_loss(x_gnn_recon, x_img)
        loss_size = F.mse_loss(pred_size, target_size)
        
        # VAE Baseline Loss (just for comparison in logs)
        loss_recon_vae_smart = F.mse_loss(x_vae_smart, x_img)
        
        total_loss = (self.lambda_recon * loss_recon_gnn) + \
                     (self.lambda_latent * loss_latent) + \
                     (self.lambda_size * loss_size)
        
        pred_size_real = torch.expm1(pred_size) # Un-log size
        
        # Logging
        self.log('test/loss', total_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_gnn', loss_recon_gnn, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_vae_smart', loss_recon_vae_smart, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_size', loss_size, on_step=False, on_epoch=True, batch_size=x_img.size(0))

        return {
            'loss': total_loss,
            'x_gt': x_img,
            'x_vae_smart': x_vae_smart, # Smart VAE result
            'x_gnn_recon': x_gnn_recon, # GNN result
            'edge_index': edge_index,
            'label_ids': label_ids,
            'target_size': raw_size,
            'pred_size': pred_size_real
        }

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        """
        Save visualization:
        Creates a folder per graph sample containing:
        1. overview.png (Graph structure plot)
        2. node_{i}_gt.png
        3. node_{i}_vae.png
        4. node_{i}_gnn.png
        """
        # Only save every 10 batches to save time/space, or remove condition to save all
        if batch_idx % 5 != 0:
            return
        
        x_gt = outputs['x_gt']
        x_vae_smart = outputs['x_vae_smart']
        x_gnn_recon = outputs['x_gnn_recon']
        edge_index = outputs['edge_index']
        label_ids = outputs['label_ids']
        raw_size = outputs['target_size']
        pred_size = outputs['pred_size']
        
        # Create directory for this specific graph sample
        sample_dir = os.path.join(self.logger.save_dir, "test_visualizations_gnn", f"sample_{batch_idx}")
        os.makedirs(sample_dir, exist_ok=True)
        
        # ----------       
        #  # edge_index 是 [2, E] 的 Tensor，tolist() 后变成 [[源节点列表...], [目标节点列表...]]
        edge_list = edge_index.detach().cpu().tolist()
        nodes_list = []
        N = x_gt.size(0)
        raw_size_np = raw_size.detach().cpu().numpy() # [N, 2]
        
        for i in range(N):
            nodes_list.append({
                "id": i+1,
                "x": 400, # 默认值
                "y": 400, # 默认值
                "size": {
                    "width": int(raw_size_np[i][0]),
                    "height": int(raw_size_np[i][1])
                }
            })
        json_path = os.path.join(sample_dir, "graph.json")
        with open(json_path, 'w') as f:
            f.write('{\n  "nodes": [\n')
            # 使用列表解析将每个 node 转为 json string，并添加缩进和逗号换行
            f.write(",\n".join(f"    {json.dumps(node)}" for node in nodes_list))
            f.write('\n  ],\n  "edges": [\n')
            # 同样处理 edges，保持 [src_list] 和 [dst_list] 各占一行
            f.write(",\n".join(f"    {json.dumps(edge)}" for edge in edge_list))
            f.write('\n  ]\n}')
        # 1. Save Overview (Graph Structure Visualization)
        # Using the Smart VAE result as the middle column
        self.visualize_graph_with_nodes(
            x_gt, x_vae_smart, x_gnn_recon, edge_index, label_ids, raw_size, pred_size,
            save_path=os.path.join(sample_dir, "overview.png")
        )
       
        
        # 2. Save Individual Images
        # Convert to numpy (0-1 range roughly, maybe logits depending on decode)
        # Typically x is [0,1] or [-1,1], VAE usually outputs logits or sigmoid. 
        # Assuming sigmoid applied inside decode or logic handled. 
        # CVAEModel decode output seems to be logits. Let's apply sigmoid for saving if needed.
        # But wait, filter_generateV2 usually returns probabilities/sigmoid if is_logits=False.
        # Let's assume they are roughly in displayable range.
        
        N = x_gt.size(0)
        x_gt_np = x_gt.detach().cpu().numpy()
        x_vae_np = torch.sigmoid(x_vae_smart).detach().cpu().numpy() # Apply sigmoid for safety/visualization
        x_gnn_np = torch.sigmoid(x_gnn_recon).detach().cpu().numpy()
        
        for i in range(N):
            # Format: labelid_nodeidx_type.png
            lbl = int(label_ids[i].item())

            plt.imsave(os.path.join(sample_dir, f"node_{i}_label_{lbl}_vae.png"), 
                x_vae_np[i, 0], cmap='gray')
            
            # Save GNN Recon
            plt.imsave(os.path.join(sample_dir, f"node_{i}_label_{lbl}_gnn.png"), 
                       x_gnn_np[i, 0], cmap='gray')
        
        print(f"Saved visualization for batch {batch_idx} in {sample_dir}")

    def visualize_graph_with_nodes(self, x_gt, x_vae_recon, x_gnn_recon, edge_index, label_ids, raw_size, pred_size, save_path):
        """
        Create comprehensive visualization with:
        1. Graph structure with GT node images
        2. Graph structure with Smart VAE node images
        3. Graph structure with GNN optimized node images
        """
        N = x_gt.size(0)
        
        # Apply sigmoid for visualization if they are logits
        # (Assuming x_gt is already [0,1])
        x_gt_np = x_gt.detach().cpu().numpy()
        x_vae_np = torch.sigmoid(x_vae_recon).detach().cpu().numpy()
        x_gnn_np = torch.sigmoid(x_gnn_recon).detach().cpu().numpy()
        
        edge_index_np = edge_index.detach().cpu().numpy()
        label_ids_np = label_ids.detach().cpu().numpy()
        raw_size_np = raw_size.detach().cpu().numpy()
        pred_size_np = pred_size.detach().cpu().numpy()
        
        # Create NetworkX graph for layout
        G = nx.Graph()
        G.add_nodes_from(range(N))
        edges = edge_index_np.T.tolist()
        G.add_edges_from(edges)
        
        # Get layout
        pos = nx.spring_layout(G, seed=42, k=2, iterations=50)
        
        # Create figure with 3 subplots (one for each type)
        fig = plt.figure(figsize=(24, 8))
        
        titles = ['Ground Truth', 'Smart VAE (Filtered)', 'GNN Optimized']
        data_list = [x_gt_np, x_vae_np, x_gnn_np]
        size_list = [raw_size_np, raw_size_np, pred_size_np]
        
        for idx, (title, data) in enumerate(zip(titles, data_list)):
            ax = fig.add_subplot(1, 3, idx + 1)
            ax.set_title(title, fontsize=16, fontweight='bold')
            ax.axis('off')
            
            # Draw edges
            for edge in edges:
                x_coords = [pos[edge[0]][0], pos[edge[1]][0]]
                y_coords = [pos[edge[0]][1], pos[edge[1]][1]]
                ax.plot(x_coords, y_coords, 'k-', alpha=0.3, linewidth=2, zorder=1)
            
            # Draw nodes with images
            current_sizes = size_list[idx]

            for node_idx in range(N):
                x, y = pos[node_idx]
                
                # Get node image
                img = data[node_idx, 0]  # [128, 128]
                
                # Calculate dynamic size based on log(size)
                w_mm, h_mm = current_sizes[node_idx]
                # Scale factor customization
                scale_factor = 0.05 
                w_display = np.log1p(w_mm) * scale_factor
                h_display = np.log1p(h_mm) * scale_factor
                
                # Clamp minimum size to avoid invisible nodes
                w_display = max(w_display, 0.05)
                h_display = max(h_display, 0.05)

                # Create inset axes for the image
                extent = [x - w_display/2, x + w_display/2, 
                         y - h_display/2, y + h_display/2]
                
                ax.imshow(img, cmap='gray', extent=extent, zorder=2, 
                         interpolation='bilinear', aspect='auto')
                
                # Add label text below the node
                ax.text(x, y - h_display/2 - 0.05, 
                    f"Node {node_idx}\nLabel: {label_ids_np[node_idx]}\nSize: {current_sizes[node_idx][0]:.1f}x{current_sizes[node_idx][1]:.1f}", 
                       ha='center', va='top', fontsize=8, 
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
            
            # Set axis limits with some padding
            x_values = [pos[i][0] for i in range(N)]
            y_values = [pos[i][1] for i in range(N)]
            padding = 0.3
            ax.set_xlim(min(x_values) - padding, max(x_values) + padding)
            ax.set_ylim(min(y_values) - padding, max(y_values) + padding)
            ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
       