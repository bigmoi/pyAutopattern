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
# 1. GNN Refiner 模型定义
# ==========================================

class GATResidualBlock(nn.Module):
    """
    带残差连接和 LayerNorm 的 GATv2 模块
    """
    def __init__(self, channels, heads=4, dropout=0.1):
        super().__init__()
        # concat=False 保证输出维度不膨胀，便于直接做残差加法
        self.gat = GATv2Conv(channels, channels, heads=heads, concat=False, dropout=dropout)
        self.norm = LayerNorm(channels)
        self.act = nn.SiLU()

    def forward(self, x, edge_index):
        identity = x
        out = self.norm(x)
        out = self.gat(out, edge_index)
        # 残差连接：保留原有特征，叠加图注意力计算出的变化
        return identity + self.act(out)

class LatentGNNRefiner(nn.Module):
    def __init__(self, in_channels, lpe_dim=8, hidden_channels=512, num_layers=3, heads=4):
        super().__init__()
        
        # 1. Stem: 特征融合层
        # 将 [Latent(1024)] 与 [LPE(8)] 拼接，映射到隐藏层
        self.stem = nn.Linear(in_channels + lpe_dim, hidden_channels)
        
        # 2. Backbone: 深层图网络
        self.layers = nn.ModuleList([
            GATResidualBlock(hidden_channels, heads=heads) 
            for _ in range(num_layers)
        ])
        
        # 3. Head: 输出层
        # 预测的是"修正偏移量 (Residual Delta)"，而不是全新的 Latent
        self.head = nn.Linear(hidden_channels, in_channels)
        self.norm = nn.LayerNorm(in_channels)
        
        # [Trick] 零初始化：
        # 让 GNN 初始输出为 0，即初始阶段 z_refined = z_input
        # 这能防止训练初期 GNN 剧烈破坏 DiT 生成的本来还不错的结构
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, lpe, edge_index):
        """
        x: [Total_Nodes, C, H, W] -> [N, 4, 16, 16]
        lpe: [Total_Nodes, lpe_dim]
        edge_index: [2, E]
        """
        B_nodes, C, H, W = x.shape
        
        # --- 1. 特征展平与位置编码融合 ---
        # [N, C, H, W] -> [N, C*H*W] -> [N, 1024]
        x_flat = x.reshape(B_nodes, -1)
        
        # 拼接 GPS 坐标 (LPE)
        feat = torch.cat([x_flat, lpe], dim=-1) # [N, 1024 + 8]
        
        # --- 2. GNN 消息传递 ---
        h = self.stem(feat)
        for layer in self.layers:
            h = layer(h, edge_index)
        
        # --- 3. 残差修正 ---
        delta = self.head(h)
        out = x_flat + delta 
        
        return out.view(B_nodes, C, H, W)

# ==========================================
# ==========================================

class RefinedLatentDiffusion(pl.LightningModule):
    def __init__(self, model_config):
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        
        # --- 1. 加载并彻底冻结 LDM ---
        print(f"Loading Frozen LDM from {model_config['ldm_ckpt_path']}...")
        self.ldm = LatentDiffusion.load_from_checkpoint(model_config['ldm_ckpt_path'])
        self.ldm.eval()
        self.ldm.requires_grad_(False) # 确保 DiT 权重完全不更新
        
        # --- 2. 实例化 GNN 精炼器 ---
        latent_dim = model_config['latent_channels'] * (model_config['latent_size']**2)
        self.refiner = LatentGNNRefiner(
            in_channels=latent_dim,
            lpe_dim=model_config.get('lpe_dim', 8),
            hidden_channels=model_config.get('gnn_hidden', 256),
            num_layers=model_config.get('gnn_layers', 3),
            heads=model_config.get('gnn_heads', 4)
        )

    def training_step(self, batch, batch_idx):
        raw_image = batch.image
        edge_index = batch.edge_index
        labels = batch.labelid
        LPE = batch.LPE
        cond_struct = batch.cond_struct
        
        
        # 1. 获取真值锚点 (GT Latent)
        with torch.no_grad():
            processed_img = raw_image * 2.0 - 1.0
            z_gt = self.ldm.encode_first_stage(processed_img, batch)
                        
            # 让 DiT 亲自跑 10 步采样。
            # 这会生成一个"包含 DiT 特有结构缺陷"的 Latent，作为 GNN 的负样本素材。
            z_input = self.ldm.sample(
               labels, LPE, cond_struct,num_inference_steps=10, guidance_scale=2.5,laten=True
            )

        # 2. GNN 精炼
        # GNN 看着 LPE (我是谁，我在哪) 和 z_input (DiT画坏的图)
        # 试图将其修回 z_gt
        z_refined = self.refiner(z_input, LPE, edge_index)
        
        # 3. 计算 Loss (Latent Space MSE)
        loss_mse = F.mse_loss(z_refined, z_gt)
        
        self.log("train/loss", loss_mse, prog_bar=True, batch_size=raw_image.shape[0])
        return loss_mse

    def validation_step(self, batch, batch_idx):
        # 验证逻辑同理，固定一个 t_start 以便观察指标稳定性
        raw_image = batch.image
        edge_index = batch.edge_index
        labels = batch.labelid
        LPE = batch.LPE
        cond_struct = batch.cond_struct
        
        with torch.no_grad():
            z_gt = self.ldm.encode_first_stage(raw_image * 2.0 - 1.0, batch)
            
            z_input = self.ldm.sample(
               labels, LPE, cond_struct,num_inference_steps=10, guidance_scale=2.5,laten=True
            )
            
            z_refined = self.refiner(z_input, LPE, edge_index)
            
            loss = F.mse_loss(z_refined, z_gt)
            loss_baseline = F.mse_loss(z_input, z_gt) # 看看 GNN 是否比 DiT 直出更好
            
            self.log("val/loss", loss, prog_bar=True,batch_size=raw_image.shape[0])
            self.log("val/baseline_loss", loss_baseline,batch_size=raw_image.shape[0])
            
            # --- Visualization ---
            if batch_idx == 0:
                self.visualize_results(batch, z_gt, z_input, z_refined, batch_idx)

    def visualize_results(self, batch, z_gt, z_input, z_refined, batch_idx):
        """
        可视化对比: GT vs DiT直出(Input) vs GNN精炼(Refined)
        """
        # 解码 Latent 到 Pixel Space
        # decode_first_stage 返回值通常在 [-1, 1] 左右 (取决于 VAE)
        # 我们进行统一归一化处理到 [0, 1]
        with torch.no_grad():
            # 1. Decode
            rec_gt = self.ldm.decode_first_stage(z_gt, batch)
            rec_input = self.ldm.decode_first_stage(z_input, batch)
            rec_refined = self.ldm.decode_first_stage(z_refined, batch)
            
            # 2. Normalize & Clamp [0, 1]
            x_gt = (rec_gt + 1.0) / 2.0
            x_input = (rec_input + 1.0) / 2.0
            x_refined = (rec_refined + 1.0) / 2.0
            
            x_gt = torch.clamp(x_gt, 0.0, 1.0)
            x_input = torch.clamp(x_input, 0.0, 1.0)
            x_refined = torch.clamp(x_refined, 0.0, 1.0)

        bsz = x_gt.shape[0]
        # 保存路径
        base_dir = self.logger.log_dir if self.logger else "logs"
        save_dir = os.path.join(base_dir, "test_visualizations_gnn")
        os.makedirs(save_dir, exist_ok=True)
        
        # 只取前 8 张做 Grid
        N = min(bsz, 8)
        
        x_gt_vis = x_gt[:N].cpu()
        x_input_vis = x_input[:N].cpu()
        x_refined_vis = x_refined[:N].cpu()
        
        # 拼接: Top: GT, Mid: DiT(Broken), Bottom: GNN(Fixed)
        comparison = torch.cat([x_gt_vis, x_input_vis, x_refined_vis], dim=0)
        
        save_path = os.path.join(save_dir, f"epoch_{self.current_epoch}_batch_{batch_idx}.png")
        if self.training or (self.trainer and self.trainer.state.stage == RunningStage.VALIDATING):
             save_image(comparison, save_path, nrow=N, normalize=False)
        elif self.trainer.state.stage == RunningStage.TESTING:
            #如果是测试阶段，保存每一个batch下的图片和gt的拼接
            for i in range(comparison.shape[0]):
                save_image(comparison[i], os.path.join(save_dir, f"test_epoch_{self.current_epoch}_batch_{batch_idx}_img_{i}.png"), normalize=False)


    @torch.no_grad()
    def sample(self, batch, num_inference_steps=50, guidance_scale=1.5):
        """
        最终推理接口
        """
        # 1. DiT 正常生成
        z_gen = self.ldm_diffusion_process(batch, num_inference_steps, guidance_scale)
        
        # 2. GNN 精炼
        z_refined = self.refiner(z_gen, batch.LPE, batch.edge_index)
        
        # 3. VAE 解码
        recons = self.ldm.decode_first_stage(z_refined, batch)
        return torch.clamp((recons + 1.0) / 2.0, 0.0, 1.0)

    def ldm_diffusion_process(self, batch, steps, cfg):
        # 你的 LDM 原始采样逻辑，只返回 Latent
        return self.ldm.sample_latents(batch, steps, cfg)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.refiner.parameters(), lr=self.model_config.get('lr', 1e-4))