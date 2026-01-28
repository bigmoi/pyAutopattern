import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, LayerNorm
from torch_geometric.data import Batch
import pytorch_lightning as pl
from models.latendiffusion import LatentDiffusion
from torchvision.utils import save_image
import os
from pytorch_lightning.trainer.states import RunningStage

# ==========================================
# 1. 镜像注意力模块 (用于特征层面的纠偏)
# ==========================================

class MirrorAttention(nn.Module):
    """
    利用 LPE 在全图中寻找拓扑对称的节点，并提取其特征作为参考。
    """
    def __init__(self, channels, lpe_dim=8):
        super().__init__()
        self.query = nn.Linear(lpe_dim, channels)
        self.key = nn.Linear(lpe_dim, channels)
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, h, lpe, h_flipped, batch_index):
        """
        h: 当前节点特征 [N, hidden]
        lpe: 位置编码 [N, lpe_dim]
        h_flipped: 预先映射好的翻转特征池 [N, hidden]
        batch_index: 节点所属图的索引
        """
        # 谱图理论中，对称点的 LPE 满足 phi_i ≈ ±phi_j，取绝对值处理
        lpe_abs = torch.abs(lpe)
        q = self.query(lpe_abs)
        k = self.key(lpe_abs)
        
        # 计算注意力得分 [N, N]
        attn = torch.matmul(q, k.transpose(0, 1)) / (q.shape[-1]**0.5)
        
        # 隔离 Batch：不同衣服之间不产生纠偏关系
        mask = (batch_index.unsqueeze(0) == batch_index.unsqueeze(1))
        
        # 修复 FP16 溢出：使用 -1e4 替代 -1e9
        fill_value = -1e4 if attn.dtype == torch.float16 else -1e9
        attn = attn.masked_fill(~mask, fill_value)
        attn = F.softmax(attn / self.temperature, dim=-1)
        
        # 聚合镜像节点的翻转特征
        h_mirror = torch.matmul(attn, h_flipped)
        return h_mirror

# ==========================================
# 2. GNN Refiner 核心架构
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
    def __init__(self, in_channels, lpe_dim=8, hidden_channels=256, num_layers=3, heads=4):
        super().__init__()
        # Stem: 接收 Latent(1024) + LPE(8)
        self.stem = nn.Linear(in_channels + lpe_dim, hidden_channels)
        
        self.layers = nn.ModuleList([
            GATResidualBlock(hidden_channels, heads=heads) 
            for _ in range(num_layers)
        ])
        
        # 纠偏层
        self.mirror_gate = MirrorAttention(hidden_channels, lpe_dim)
        
        # 输出层：预测 Delta
        self.head = nn.Linear(hidden_channels, in_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, lpe, edge_index, batch_index):
        """
        x: [N, 4, 16, 16]
        """
        B_nodes, C, H, W = x.shape
        x_flat = x.reshape(B_nodes, -1) # [N, 1024]
        
        # --- 准备翻转参考特征 (在 1024 维度操作以避开 view 错误) ---
        x_flipped_spatial = torch.flip(x, dims=[-1]) 
        x_flipped_flat = x_flipped_spatial.reshape(B_nodes, -1)
        
        # --- 映射到隐藏空间 ---
        h = self.stem(torch.cat([x_flat, lpe], dim=-1))
        h_flipped_ref = self.stem(torch.cat([x_flipped_flat, lpe], dim=-1))
        
        # 局部图卷积
        for layer in self.layers:
            h = layer(h, edge_index)
            
        # 全局对称纠偏
        h_mirror = self.mirror_gate(h, lpe, h_flipped_ref, batch_index)
        
        # 修正逻辑：向镜像特征靠拢
        h = h + 0.1 * (h_mirror - h)
        
        delta = self.head(h)
        out = x_flat + delta 
        return out.view(B_nodes, C, H, W)

# ==========================================
# 3. 训练与全图 Loss 系统
# ==========================================

class RefinedLatentDiffusion(pl.LightningModule):
    def __init__(self, model_config):
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        
        # 加载 LDM 并冻结
        self.ldm = LatentDiffusion.load_from_checkpoint(model_config['ldm_ckpt_path'])
        self.ldm.eval()
        self.ldm.requires_grad_(False)
        
        latent_dim = model_config['latent_channels'] * (model_config['latent_size']**2)
        self.refiner = LatentGNNRefiner(
            in_channels=latent_dim,
            lpe_dim=model_config.get('lpe_dim', 8),
            hidden_channels=model_config.get('gnn_hidden', 256),
            num_layers=model_config.get('gnn_layers', 3),
            heads=model_config.get('gnn_heads', 4)
        )

    def compute_symmetry_energy(self, z, lpe, batch_index):
        """
        自监督对称能量损失：全图视角下衡量镜像一致性。
        """
        N = z.shape[0]
        z_flat = z.reshape(N, -1)
        
        # 基于 LPE 绝对值计算全图匹配
        lpe_abs = torch.abs(lpe)
        dist_lpe = torch.cdist(lpe_abs, lpe_abs)
        
        # 隔离 Batch 且建立软匹配权重
        mask = (batch_index.unsqueeze(0) == batch_index.unsqueeze(1)).float()
        S = torch.exp(-dist_lpe / 0.1) * mask
        S = S / (S.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 计算镜像目标
        z_flipped = torch.flip(z, dims=[-1]).reshape(N, -1)
        z_target = torch.matmul(S, z_flipped)
        
        return F.mse_loss(z_flat, z_target)

    def training_step(self, batch, batch_idx):
        raw_image = batch.image
        LPE = batch.LPE
        edge_index = batch.edge_index
        batch_idx_vec = batch.batch
        
        with torch.no_grad():
            # 获取 GT 和生成输入
            z_gt = self.ldm.encode_first_stage(raw_image * 2.0 - 1.0, batch)
            z_input = self.ldm.sample(
                batch.labelid, LPE, batch.cond_struct, 
                num_inference_steps=10, guidance_scale=1, laten=True
            )

        # GNN 纠偏
        z_refined = self.refiner(z_input, LPE, edge_index, batch_idx_vec)
        
        # Loss 1: 语义保真度 (MSE vs GT)
        loss_mse = F.mse_loss(z_refined, z_gt)
        loss_anchor = F.mse_loss(z_refined, z_input)
        # Loss 2: 结构纠偏度 (Symmetry Energy)
        # 强制全图拓扑对称的零件在内容上也对称
        loss_sym = self.compute_symmetry_energy(z_refined, LPE, batch_idx_vec)
        
        total_loss = loss_mse + loss_anchor + 2.0 * loss_sym # 权重可调 不侧重相似度，侧重对称性
        
        self.log_dict({
            "train/loss": total_loss,
            "train/anchor": loss_anchor,
            "train/mse": loss_mse,
            "train/sym_energy": loss_sym
        }, prog_bar=True, batch_size=raw_image.shape[0])
        
        return total_loss

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            z_gt = self.ldm.encode_first_stage(batch.image * 2.0 - 1.0, batch)
            z_input = self.ldm.sample(
                batch.labelid, batch.LPE, batch.cond_struct, 
                num_inference_steps=10, guidance_scale=2.5, laten=True
            )
            z_refined = self.refiner(z_input, batch.LPE, batch.edge_index, batch.batch)
            
            loss = F.mse_loss(z_refined, z_gt)
            self.log("val/loss", loss, prog_bar=True, batch_size=batch.image.shape[0])
            
            if batch_idx == 0:
                self.visualize_results(batch, z_gt, z_input, z_refined, batch_idx)

    # ==========================================
    # 推理与可视化逻辑
    # ==========================================

    @torch.no_grad()
    def sample(self,labelid, LPE, cond_struct, num_inference_steps=50, guidance_scale=1.5):
        # 判定 batch_index


       

        z_gen = self.ldm.sample_latents(labelid, LPE, cond_struct, num_inference_steps, guidance_scale)

        num_nodes = z_gen.shape[0]
        batch_index = torch.zeros(num_nodes, dtype=torch.long, device=z_gen.device)#推理时使用单独图， batch_index 全 0

        z_refined = self.refiner(z_gen, LPE, cond_struct.edge_index, batch_index)
        
        recons = self.ldm.decode_first_stage(z_refined, None)
        return torch.clamp((recons + 1.0) / 2.0, 0.0, 1.0)

    def visualize_results(self, batch, z_gt, z_input, z_refined, batch_idx):
        save_dir = os.path.join(self.logger.log_dir if self.logger else "logs", "visualizations")
        os.makedirs(save_dir, exist_ok=True)
        
        with torch.no_grad():
            x_gt = torch.clamp((self.ldm.decode_first_stage(z_gt, batch) + 1.0) / 2.0, 0.0, 1.0)
            x_in = torch.clamp((self.ldm.decode_first_stage(z_input, batch) + 1.0) / 2.0, 0.0, 1.0)
            x_rf = torch.clamp((self.ldm.decode_first_stage(z_refined, batch) + 1.0) / 2.0, 0.0, 1.0)
            
        N = min(x_gt.shape[0], 8)
        comparison = torch.cat([x_gt[:N], x_in[:N], x_rf[:N]], dim=0).cpu()
        save_image(comparison, os.path.join(save_dir, f"val_ep{self.current_epoch}.png"), nrow=N)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.refiner.parameters(), lr=self.model_config.get('lr', 1e-4))