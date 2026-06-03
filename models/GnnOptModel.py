from torch_geometric.nn import GCNConv, GATConv
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from .CvaeModel import CVAEModel  # Ensure CvaeModel is available for torch.load
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os
import numpy as np
import networkx as nx
from matplotlib.patches import Rectangle

class GnnOptModel(pl.LightningModule):
    def __init__(self, vae_path, in_channels, hidden_channels, out_channels, model_type='GCN',
                 lr=1e-3, lambda_latent=1.0, lambda_recon=1.0, vae_config=None):
        super(GnnOptModel, self).__init__()

        self.save_hyperparameters()
        self.model_type = model_type
        self.in_channels = in_channels  #这里应该是隐特征展平后的维度
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.lr = lr
        self.lambda_latent = lambda_latent
        self.lambda_recon = lambda_recon

        if model_type == 'GCN':
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            self.conv3 = GCNConv(hidden_channels, out_channels)
        elif model_type == 'GAT':
            self.conv1 = GATConv(in_channels, hidden_channels)
            self.conv2 = GATConv(hidden_channels, out_channels) 
        
        # Load VAE and freeze it
        # Use load_from_checkpoint for Lightning checkpoints (.ckpt)
        self.vae = CVAEModel.load_from_checkpoint(vae_path, map_location='cpu', model_config=vae_config)
        
        self.vae.freeze() 
        self.vae.eval() # Ensure VAE is in eval mode (dropout off, etc)

    def forward(self, x, edge_index):
        """
        GNN Forward Pass
        x: [N, in_channels] - Latent vectors from VAE
        edge_index: [2, E] - Graph connectivity
        带残差的图卷积网络，由于层次较少，这边进行硬编码
        """
        if self.model_type == 'GCN':
            residual = x
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            # Residual connection if shapes match
            if x.shape == residual.shape:
                 x = x + residual

            residual = x
            x = self.conv2(x, edge_index)
            # No activation on output for latent regression
            if x.shape == residual.shape:
                x = x + residual
            
            residual = x
            x = self.conv3(x, edge_index)
            # No activation on output for latent regression
            if x.shape == residual.shape:
                x = x + residual

        elif self.model_type == 'GAT':
            x = self.conv1(x, edge_index)
            x = F.elu(x)
            x = self.conv2(x, edge_index)
        
        return x

    def training_step(self, batch, batch_idx):
        """
        batch: 
            - If PyG DataBatch: attributes .x, .edge_index, etc.
            - If Dict (WholeGraphDataset): {'features': [1,N,C,H,W], 'edges': [1,2,E], 'cond': {...}}
        """
        
        # 1. Prepare Data
        if isinstance(batch, dict):
            # Handle WholeGraphDataset dict output (assuming batch_size=1)
            # Remove the batch dimension added by DataLoader [1, ...]
            x_img = batch['features'].squeeze(0)      # [N, 1, 128, 128]
            edge_index = batch['edges'].squeeze(0)    # [2, E]
            
            cond = batch['cond']
            label_ids = cond['labelid'].squeeze(0)    # [N]
            lpe = cond['LPE'].squeeze(0)              # [N, LPE_dim]
            cond_struct = cond['cond_struct'].squeeze(0) # [N, Struct_dim]
        else:
            # Handle PyG DataBatch object
            x_img = batch.x
            edge_index = batch.edge_index
            label_ids = batch.y
            lpe = batch.LPE
            cond_struct = batch.cond_struct
        
        # 2. Get VAE Embeddings (Ground Truth & Input)
        # We use torch.no_grad() for VAE part as it is frozen
        with torch.no_grad():
            # Get condition embedding: y_cond
            # CvaeModel.condiemb(textlable, lpe, condi_struct)
            y_cond = self.vae.condiemb(label_ids, lpe, cond_struct)
            
            # Encode to get Posterior
            posterior_gt = self.vae.encode(x_img, y_cond)
            posterior_ge = self.vae.make_prior(y_cond)
            # GT Latent: The mean of the posterior (best guess for this image)
            z_gt = posterior_gt.mode()
            
            # Input Latent: Sample from posterior (contains noise to be corrected)
            z_input = posterior_ge.mode()
            
        # 3. GNN Refinement
        # The GNN tries to predict a better latent (closer to GT mean, and better for reconstruction)
        # using graph context.
        z_refined = self(z_input, edge_index)
        
        # 4. Reconstruction
        # Decode the refined latent
        # We reuse the condition embedding y_cond
        x_recon = self.vae.decode(z_refined, y_cond)
        
        # 5. Calculate Losses
        
        # Loss 1: Latent Vector Correction Loss
        # Pull refined latent towards the deterministic GT mean
        #使用图网络优化后的潜在向量去接近VAE编码器得到的潜在均值，存疑，暂定优化目标
        loss_latent = F.mse_loss(z_refined, z_gt)
        
        # Loss 2: Reconstruction MSE
        # Ensure the refined latent still reconstructs the image well (or better)
        #优化目标二，使用图网络优化后的潜在向量解码重建图像去接近真实图像
        loss_recon = F.mse_loss(x_recon, x_img)
        
        # Total Loss
        loss = (self.lambda_recon * loss_recon) + (self.lambda_latent * loss_latent)
        
        # Logging
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=x_img.size(0))
        self.log('train/loss_recon', loss_recon, on_step=True, on_epoch=True, batch_size=x_img.size(0))
        self.log('train/loss_latent', loss_latent, on_step=True, on_epoch=True, batch_size=x_img.size(0))
        
        return loss
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

    def test_step(self, batch, batch_idx):
        """
        Test step with visualization
        """
        # 1. Prepare Data
        if isinstance(batch, dict):
            x_img = batch['features'].squeeze(0)      # [N, 1, 128, 128]
            edge_index = batch['edges'].squeeze(0)    # [2, E]
            
            cond = batch['cond']
            label_ids = cond['labelid'].squeeze(0)    # [N]
            lpe = cond['LPE'].squeeze(0)              # [N, LPE_dim]
            cond_struct = cond['cond_struct'].squeeze(0) # [N, Struct_dim]
        else:
            x_img = batch.x
            edge_index = batch.edge_index
            label_ids = batch.y
            lpe = batch.LPE
            cond_struct = batch.cond_struct
        
        # 2. Get VAE Embeddings and reconstructions
        with torch.no_grad():
            # Get condition embedding
            y_cond = self.vae.condiemb(label_ids, lpe, cond_struct)
            
            # Encode to get Posterior
            posterior_gt = self.vae.encode(x_img, y_cond)
            posterior_ge = self.vae.make_prior(y_cond)
            
            # GT Latent
            #这里暂时保留时使用随机采样，后续使用均值评估修复效果 
            z_gt = posterior_gt.mode()
            
            # Input Latent (with noise)
            z_input = posterior_ge.mode()
            
            # VAE Reconstruction (from noisy latent)
            x_vae_recon = self.vae.decode(z_input, y_cond)
            
        # 3. GNN Refinement
        z_refined = self(z_input, edge_index)
        
        # 4. GNN-based Reconstruction
        with torch.no_grad():
            x_gnn_recon = self.vae.decode(z_refined, y_cond)
        
        # 5. Calculate Losses
        loss_latent = F.mse_loss(z_refined, z_gt)
        loss_recon_vae = F.mse_loss(x_vae_recon, x_img)
        loss_recon_gnn = F.mse_loss(x_gnn_recon, x_img)
        
        total_loss = (self.lambda_recon * loss_recon_gnn) + (self.lambda_latent * loss_latent)
        
        # Logging
        self.log('test/loss', total_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_vae', loss_recon_vae, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_recon_gnn', loss_recon_gnn, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        self.log('test/loss_latent', loss_latent, on_step=False, on_epoch=True, batch_size=x_img.size(0))
        
        return {
            'loss': total_loss,
            'x_gt': x_img,
            'x_vae_recon': x_vae_recon,
            'x_gnn_recon': x_gnn_recon,
            'edge_index': edge_index,
            'label_ids': label_ids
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
        
        # Create save directory
        save_dir = os.path.join(self.logger.save_dir, "test_visualizations_gnn")
        os.makedirs(save_dir, exist_ok=True)
        
        # Number of nodes
        N = x_gt.size(0)
        
        # Create figure with graph structure and node visualizations
        self.visualize_graph_with_nodes(
            x_gt, x_vae_recon, x_gnn_recon, edge_index, label_ids,
            save_path=os.path.join(save_dir, f"batch_{batch_idx}.png")
        )
    
    def visualize_graph_with_nodes(self, x_gt, x_vae_recon, x_gnn_recon, edge_index, label_ids, save_path):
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
            node_size = 0.15  # Size of node image in data coordinates
            for node_idx in range(N):
                x, y = pos[node_idx]
                
                # Get node image
                img = data[node_idx, 0]  # [128, 128]
                
                # Create inset axes for the image
                # Calculate extent for the image
                extent = [x - node_size/2, x + node_size/2, 
                         y - node_size/2, y + node_size/2]
                
                ax.imshow(img, cmap='gray', extent=extent, zorder=2, 
                         interpolation='bilinear', aspect='auto')
                
                # Add label text below the node
                ax.text(x, y - node_size/2 - 0.05, f"Node {node_idx}\nLabel: {label_ids_np[node_idx]}", 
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
