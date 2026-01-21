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
            nn.Linear(hidden_channels+vae_config["hidden_size"], hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 2), # 输出预测的 [w, h]
        )

        # Load VAE and freeze it
        self.vae = CVAEModel.load_from_checkpoint(vae_path, map_location='cpu', model_config=vae_config)
        self.vae.freeze() 
        self.vae.eval() 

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
            residual = x
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            if x.shape == residual.shape:
                 x = x + residual

            residual = x
            x = self.conv2(x, edge_index)
            # 这里的 x (hidden state) 包含了丰富的上下文信息，是分支的起点
            
            # --- Branch 1: Size Prediction (尺寸分支) --- # <--- [修改]
            # 注意：额外加入条件向量 y_cond
            pred_size = self.size_head(torch.cat([x, y_cond], dim=-1)) 
            
            # --- Branch 2: Shape Refinement (形状分支) ---
            # 继续通过 conv3 映射到潜在空间维度
            if x.shape == residual.shape:
                x_for_shape = x + residual
            else:
                x_for_shape = x
            
            z_refined = self.conv3(x_for_shape, edge_index)
            # conv3 后通常不加激活，因为 latent code 可以是负数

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
        loss_size = F.mse_loss(pred_size, target_size)
        
        # Total Loss
        loss = (self.lambda_recon * loss_recon) + \
               (self.lambda_latent * loss_latent) + \
               (self.lambda_size * loss_size) # <--- [修改] 加入尺寸损失
        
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
        # 1. Prepare Data
        if isinstance(batch, dict):
            x_img = batch['features'].squeeze(0)
            edge_index = batch['edges'].squeeze(0)
            # <--- [修改] 获取尺寸
            raw_size = batch.get('size', torch.zeros(x_img.size(0), 2).to(x_img.device)).squeeze(0)
            target_size = torch.log1p(raw_size)

            cond = batch['cond']
            label_ids = cond['labelid'].squeeze(0)
            lpe = cond['LPE'].squeeze(0)
            cond_struct = cond['cond_struct'].squeeze(0)
        else:
            x_img = batch.x
            edge_index = batch.edge_index
            target_size = getattr(batch, 'size', torch.zeros(x_img.size(0), 2).to(x_img.device)) # <--- [修改]
            label_ids = batch.y
            lpe = batch.LPE
            cond_struct = batch.cond_struct
        
        # 2. VAE
        with torch.no_grad():
            y_cond = self.vae.condiemb(label_ids, lpe, cond_struct)
            posterior_gt = self.vae.encode(x_img, y_cond)
            posterior_ge = self.vae.make_prior(y_cond)
            z_gt = posterior_gt.mode()
            z_input = posterior_ge.mode()
            x_vae_recon = self.vae.decode(z_input, y_cond)
            
        # 3. GNN Forward
        z_refined, pred_size = self(z_input, edge_index,y_cond) # <--- [修改]
        
        # 4. GNN-based Reconstruction
        with torch.no_grad():
            x_gnn_recon = self.vae.decode(z_refined, y_cond)
        
        # 5. Losses
        loss_latent = F.mse_loss(z_refined, z_gt)
        loss_recon_vae = F.mse_loss(x_vae_recon, x_img)
        loss_recon_gnn = F.mse_loss(x_gnn_recon, x_img)
        loss_size = F.mse_loss(pred_size, target_size) # <--- [修改]
        
        total_loss = (self.lambda_recon * loss_recon_gnn) + \
                     (self.lambda_latent * loss_latent) + \
                     (self.lambda_size * loss_size) # <--- [修改]
        pred_size_real = torch.expm1(pred_size) # 将预测的size反归一化回实际尺寸
        # Logging
        self.log('test/loss', total_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_vae', loss_recon_vae, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_gnn', loss_recon_gnn, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_latent', loss_latent, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_size', loss_size, on_step=False, on_epoch=True, batch_size=x_img.size(0)) # <--- [修改]
        
        return {
            'loss': total_loss,
            'x_gt': x_img,
            'x_vae_recon': x_vae_recon,
            'x_gnn_recon': x_gnn_recon,
            'edge_index': edge_index,
            'label_ids': label_ids,
            'target_size': raw_size, # <---  传递原始size以便后续使用
            'pred_size': pred_size_real      # 预测得到的实际size（mm）
        }

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        """
        Save visualization every 100 samples
        """
        # Only save every 100 batches
        if batch_idx % 100 != 0:
            return
        
        x_gt = outputs['x_gt']
        x_vae_recon = outputs['x_vae_recon']
        x_gnn_recon = outputs['x_gnn_recon']
        edge_index = outputs['edge_index']
        label_ids = outputs['label_ids']
        raw_size = outputs['target_size']
        pred_size = outputs['pred_size']
        # Create save directory
        save_dir = os.path.join(self.logger.save_dir, "test_visualizations_gnn")
        os.makedirs(save_dir, exist_ok=True)
        
        # Number of nodes
        N = x_gt.size(0)
        print(f"Batch {batch_idx}: Target Size vs Pred Size (First Node): {raw_size[0]} vs {pred_size[0]}")

        # Create figure with graph structure and node visualizations
        self.visualize_graph_with_nodes(
            x_gt, x_vae_recon, x_gnn_recon, edge_index, label_ids,raw_size,pred_size,
            save_path=os.path.join(save_dir, f"batch_{batch_idx}.png")
        )
    
    def visualize_graph_with_nodes(self, x_gt, x_vae_recon, x_gnn_recon, edge_index, label_ids, raw_size, pred_size, save_path):
        """
        Create comprehensive visualization with:
        1. Graph structure with GT node images
        2. Graph structure with VAE reconstructed node images
        3. Graph structure with GNN optimized node images
        """
        N = x_gt.size(0)
        
        # Convert to numpy
        x_gt_np = x_gt.detach().cpu().numpy()
        x_vae_np = x_vae_recon.detach().cpu().numpy()
        x_gnn_np = x_gnn_recon.detach().cpu().numpy()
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
        
        titles = ['Ground Truth', 'VAE Reconstruction', 'GNN Optimized']
        data_list = [x_gt_np, x_vae_np, x_gnn_np]
        size_list = [raw_size_np, raw_size_np, pred_size_np]
        for idx, (title, data) in enumerate(zip(titles, data_list)):
            ax = plt.subplot(1, 3, idx + 1)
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
                 # Scale factor: log(size) * factor = display_size
                # e.g. log(500) ~ 6.2. 6.2 * 0.025 ~ 0.15 (original fixed size)
                scale_factor = 0.05 
                w_display = np.log1p(w_mm) * scale_factor
                h_display = np.log1p(h_mm) * scale_factor
                                # Clamp minimum size to avoid invisible nodes
                w_display = max(w_display, 0.05)
                h_display = max(h_display, 0.05)

                # Create inset axes for the image
                # Calculate extent for the image
                extent = [x - w_display/2, x + w_display/2, 
                         y - h_display/2, y + h_display/2]
                
                ax.imshow(img, cmap='gray', extent=extent, zorder=2, 
                         interpolation='bilinear', aspect='auto')
                
                # Add label text below the node
                ax.text(x, y - h_display/2 - 0.05, 
                    f"Node {node_idx}\nLabel: {label_ids_np[node_idx]}\nSize: {current_sizes[node_idx][0]:.1f}x{current_sizes[node_idx][1]:.1f} mm", 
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
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization to {save_path}")
