import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, LayerNorm
from torch_geometric.data import Batch
import pytorch_lightning as pl
from models.latendiffusion import LatentDiffusion
from torchvision.utils import save_image
import os
import math

# ==========================================
# 1. 语义+拓扑 双向对称交换模块
# ==========================================
class SemanticSymmetryExchange(nn.Module):
    def __init__(self, channels, lpe_dim=8, num_classes=14):
        super().__init__()
        self.temperature = 0.02 
    
        # 6:右袖 <-> 8:左袖
        # 9:右前裤 <-> 12:左前裤
        # 10:右后裤 <-> 11:左后裤
        self.symmetry_map = {
            6: 8,   8: 6,
            9: 12,  12: 9,
            10: 11, 11: 10,
            4: 4,   # 领
            0: 0,   # 腰后
            1: 1,   # 腰前
            13: 13, # 腰
            2: 2,   # 裙前中
            7: 7,   # 裙后中
            3: 3,   # 衣身前中
            5: 5    # 衣身后中
        }
        
        self.register_buffer('symmetry_lookup', torch.full((num_classes,), -1, dtype=torch.long))
        for k, v in self.symmetry_map.items():
            self.symmetry_lookup[k] = v

    def forward(self, h, h_flipped_pool, lpe, batch_index, labelid):
        """
        h: [N, C] 当前节点的特征
        h_flipped_pool: [N, C] 预先翻转并编码好的特征库 (Source Pool)
        """
        N = h.shape[0]
        
        # --- A. 构建语义掩码  ---
        target_labels = self.symmetry_lookup[labelid]#通过映射表找到对应的对称标签
        semantic_mask = (labelid.unsqueeze(0) == target_labels.unsqueeze(1)).float()#
        has_partner = (target_labels != -1).float().unsqueeze(1)
        semantic_mask = semantic_mask * has_partner
        batch_mask = (batch_index.unsqueeze(0) == batch_index.unsqueeze(1)).float()
        final_mask = semantic_mask * batch_mask
        
        # --- B. 基于 LPE 的相似度 ---
        lpe_abs = torch.abs(lpe)
        sim_matrix = -torch.cdist(lpe_abs, lpe_abs) 
        sim_masked = sim_matrix + (1.0 - final_mask) * -1e9
        
        # --- C. Dual Softmax ---
        attn_row = F.softmax(sim_masked / self.temperature, dim=-1)
        attn_col = F.softmax(sim_masked / self.temperature, dim=0)
        attn = attn_row * attn_col
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        
        # --- D. 特征聚合---        
        h_mirror = torch.matmul(attn, h_flipped_pool)
        
        return h_mirror

# ==========================================
# 2. GNN Refiner (结构修复网络)
# ==========================================

class GATResidualBlock(nn.Module):
    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__()
        self.gat = GATv2Conv(channels, channels, heads=heads, concat=False, dropout=dropout)
        self.norm = LayerNorm(channels)
        self.act = nn.SiLU()

    def forward(self, x, edge_index):
        identity = x
        out = self.norm(x)
        out = self.gat(out, edge_index)
        return identity + self.act(out)

class LatentGNNRefiner(nn.Module):
    def __init__(self, in_channels, lpe_dim=8, hidden_channels=256, num_layers=3, heads=4, num_classes=14):
        super().__init__()
        
        self.stem = nn.Linear(in_channels + lpe_dim, hidden_channels)
        
        self.layers = nn.ModuleList([
            GATResidualBlock(hidden_channels, heads=heads) 
            for _ in range(num_layers)
        ])
        
        self.mirror_exchanger = SemanticSymmetryExchange(hidden_channels, lpe_dim, num_classes)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Sigmoid()
        )
        self.fusion_proj = nn.Linear(hidden_channels, hidden_channels)

        self.head = nn.Linear(hidden_channels, in_channels)
        #零初始化 head 层，以稳定训练
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, lpe, edge_index, batch_index, labelid):
        """
        x: [N, D] 
        """
        B_nodes, D = x.shape
        
        # ==========================================
        # 1. 预计算翻转特征库 (Pre-calculate Flipped Features)
        # ==========================================
        # 必须在这里翻转，因为只有 x (原始Latent) 才有明确的空间结构
        
        # 还原空间维度
        side = int(math.sqrt(D // 4)) # 假设 channels=4, 比如 1024->16x16
        x_spatial = x.reshape(B_nodes, 4, side, side)
        
        # 几何翻转 (Flip Width)
        x_flipped_spatial = torch.flip(x_spatial, dims=[-1])
        x_flipped_flat = x_flipped_spatial.reshape(B_nodes, -1)
        
        # 将翻转后的输入，也通过 Stem 映射到隐空间
        # 这样 h_flipped_ref 就代表了"如果输入图片翻转了，它的特征应该长什么样"
        # 注意：这里我们让 LPE 保持不变，因为我们希望找到"位置对应"的特征
        h_flipped_ref = self.stem(torch.cat([x_flipped_flat, lpe], dim=-1))

        # ==========================================
        # 2. 正常编码流程
        # ==========================================
        h = self.stem(torch.cat([x, lpe], dim=-1))
        
        for layer in self.layers:
            h = layer(h, edge_index)
            
        # ==========================================
        # 3. 对称交换
        # ==========================================
        # 传入 h (当前状态) 和 h_flipped_ref (翻转的参考库)
        h_mirror = self.mirror_exchanger(h, h_flipped_ref, lpe, batch_index, labelid)
        
        # 4. 融合
        concat_feat = torch.cat([h, h_mirror], dim=-1)
        gate = self.fusion_gate(concat_feat)
        h_fused = h + gate * self.fusion_proj(h_mirror)
        
        delta = self.head(h_fused)
        return delta
# ==========================================
# 3. 训练与引导推理系统
# ==========================================

class RefinedLatentDiffusion(pl.LightningModule):
    def __init__(self, model_config):
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        
        # LDM
        self.ldm = LatentDiffusion.load_from_checkpoint(model_config['ldm_ckpt_path'])
        self.ldm.eval()
        self.ldm.requires_grad_(False)
        
        # GNN Refiner
        latent_dim = model_config['latent_channels'] * (model_config['latent_size']**2)
        self.refiner = LatentGNNRefiner(
            in_channels=latent_dim,
            lpe_dim=model_config.get('lpe_dim', 8),
            hidden_channels=model_config.get('gnn_hidden', 256),
            num_layers=model_config.get('gnn_layers', 3),
            heads=model_config.get('gnn_heads', 4),
            num_classes=14 # 你的类别数
        )
    def training_step(self, batch, batch_idx):
        # 1. 获取 GT Latent
        with torch.no_grad():
            z_gt = self.ldm.encode_first_stage(batch.image * 2.0 - 1.0, batch)
            z_gt_flat = z_gt.reshape(z_gt.shape[0], -1)
        # 2. 构造 Mask (Inpainting 任务)
        # 随机 Mask 掉 30% 的节点，迫使模型去"抄"对称点的作业
        mask_prob = self.model_config.get('mask_prob', 0.3)
        mask = torch.rand(z_gt_flat.shape[0], device=self.device) < mask_prob
        
        # 构造输入：被 Mask 的地方填 0
        z_input = z_gt_flat.clone()
        z_input[mask] = 0.0  #掩码结点广播为0

        # 3. GNN 推理
        # 输入含有 0 的 latent，输出修复量 delta
        delta = self.refiner(z_input, batch.LPE, batch.edge_index, batch.batch, batch.labelid)
        z_recon = z_input + delta
        
        # 4. Loss 计算
        # Loss Mask: 重点考核被遮挡部分的恢复情况 (Inpainting)
        loss_mask = F.mse_loss(z_recon[mask], z_gt_flat[mask])
        # Loss Keep: 未遮挡部分应保持不变 (Identity)
        loss_keep = F.mse_loss(z_recon[~mask], z_gt_flat[~mask])
        
        # 总 Loss, 保护未遮挡部分不变并鼓励遮挡部分恢复
        loss = loss_mask + 10 * loss_keep
        
        self.log_dict({
            "train/loss": loss,
            "train/inpainting": loss_mask,
            "train/identity": loss_keep
        }, prog_bar=True, batch_size=batch.num_graphs)
        
        return loss
    # ==========================================
    # 4. 推理：引导生成
    # ==========================================
    @torch.no_grad()
    def sample(self, labelid, LPE, cond_struct, num_inference_steps=50, guidance_scale=1.5, gnn_guidance_scale=.1):
        # 初始化
        c = self.ldm.model_config['latent_channels']
        h = self.ldm.model_config['latent_size']
        shape = (labelid.shape[0], c, h, h)
        z = torch.randn(shape, device=self.device)
        
        self.ldm.val_scheduler.set_timesteps(num_inference_steps)
        timesteps = self.ldm.val_scheduler.timesteps
        
        if hasattr(cond_struct, 'batch') and cond_struct.batch is not None:
            batch_index = cond_struct.batch
        else:
            batch_index = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)

        # 采样循环
        for i, t in enumerate(timesteps):
            # --- A. LDM 去噪 ---
            c_struct_vec = cond_struct.cond_struct
            cond_emb = self.ldm.cond_encoder(labelid, LPE, c_struct_vec, train_mode=False, force_drop=False)
            uncond_emb = self.ldm.cond_encoder(labelid, LPE, c_struct_vec, train_mode=False, force_drop=True)
            
            t_batch = torch.full((z.shape[0],), t.item(), device=self.device, dtype=torch.long)
            
            # CFG Prediction
            if guidance_scale > 1:
                noise_pred_uncond = self.ldm.model(z, t_batch, uncond_emb)
                noise_pred_cond = self.ldm.model(z, t_batch, cond_emb)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            else:
                noise_pred = self.ldm.model(z, t_batch, cond_emb)

            # Step: 得到当前预测的 x0 (z_pred_x0)
            step_output = self.ldm.val_scheduler.step(noise_pred, t, z)
            z_prev = step_output.prev_sample
            z_pred_x0 = step_output.pred_original_sample 
            
            # --- B. GNN 结构引导 (Structure Intervention) ---
            
            # 策略：只在中间阶段 (图像成形期) 强力介入
            progress = i / len(timesteps)
            
            if 0.2 <= progress <= 0.7:
                z_pred_x0_flat = z_pred_x0.reshape(z_pred_x0.shape[0], -1)
                
                # GNN 计算修正量
                delta = self.refiner(z_pred_x0_flat, LPE, cond_struct.edge_index, batch_index, labelid)
                delta = delta.reshape(z.shape)
                
                # 应用修正到 z_prev (下一步的输入)
                z = z_prev + gnn_guidance_scale * delta
            else:
                z = z_prev
                
        recons = self.ldm.decode_first_stage(z, None)
        return torch.clamp((recons + 1.0) / 2.0, 0.0, 1.0)
    

    def validation_step(self, batch, batch_idx):
        # 简单做一下 Loss 计算
        loss = self.training_step(batch, batch_idx)
        self.log("val/loss", loss,batch_size=batch.num_graphs)
        
        # 可视化 (Refined vs GT)
        if batch_idx == 0:
            self.visualize_results(batch, batch_idx, tag="val")
        return loss

    def test_step(self, batch, batch_idx):
        # 测试步骤：计算 Loss 并可视化
        loss = self.training_step(batch, batch_idx)
        self.log("test/loss", loss,batch_size=batch.num_graphs)
        
        # 可视化：每一批次的第一个样本
        self.visualize_results(batch, batch_idx, tag="test")
            
    def visualize_results(self, batch, batch_idx, tag="val"):
        # 提取第一个样本 (Graph)
        # Check pytorch geometric batch handling
        # We need to slice the first graph from the batch
        
        raw_image = batch.image
        LPE = batch.LPE
        labelid = batch.labelid
        # 简单起见，对整个 Batch 采样，然后只存一部分
        # 采样
        samples = self.sample(labelid, LPE, batch, num_inference_steps=20, guidance_scale=1.5, gnn_guidance_scale=1.0)
        # GT
        gt_images = raw_image
        # 拼接
        B_nodes = samples.shape[0]
        # Find nodes for first graph
        mask_first_graph = (batch.batch == 0)
        gt_first = gt_images[mask_first_graph]
        sample_first = samples[mask_first_graph]
        # Combine
        # [GT, Sample]
        viz = torch.cat([gt_first, sample_first], dim=-1) # Cat width-wise
        # Save
        save_dir = os.path.join(self.logger.log_dir, f"{tag}_visualizations")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"Epoch_{self.current_epoch}_batch_{batch_idx}_graph0.png")
        save_image(viz, save_path, nrow=4, normalize=False)

    def configure_optimizers(self):

        optimizer = torch.optim.AdamW(self.refiner.parameters(), lr=self.model_config.get('learning_rate', 1e-4))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=0.5, 
            patience=5
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
            }
                }