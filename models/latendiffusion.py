import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.trainer.states import RunningStage
from diffusers import DDPMScheduler, DDIMScheduler
from torchvision.utils import save_image
import os
import numpy as np
import yaml
from .DITdenoisor import DiTImageDenoisor
from .latenvae import AutoencoderKL

# ==========================================
# 1. 辅助模块定义 (复用 diffusion.py)
# ==========================================

class LabelEmbedder(nn.Module):
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        # num_classes 索引用于 unconditional (null) token
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def forward(self, labels, train_mode, force_drop_mask=None):
        """
        force_drop_mask: BoolTensor, True 表示该样本需要被丢弃
        """
        # 决定哪些样本需要丢弃 (变为 unconditional)
        if force_drop_mask is not None:
            drop_ids = force_drop_mask
        elif train_mode and self.dropout_prob > 0:
            # 训练模式下，内部随机生成 mask
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            # 推理/验证模式默认不丢弃
            drop_ids = torch.zeros(labels.shape[0], device=labels.device, dtype=torch.bool)

        # 将需要丢弃的 label 索引替换为 num_classes (即 null token)
        # 使用 clone 避免原地修改报错
        labels_in = labels.clone()
        labels_in[drop_ids] = self.num_classes
        
        embeddings = self.embedding_table(labels_in)
        return embeddings


class StructCondEncoder(nn.Module):
    def __init__(self, LPE_dim: int, num_types: int, hop_k: int, hidden: int, dropout_prob: float = 0.1):
        super().__init__()
        self.num_types = num_types
        self.hop_k = hop_k
        self.dropout_prob = dropout_prob
        
        # 1. Label Embedder
        self.label_embedder = LabelEmbedder(num_types, hidden, dropout_prob)
        
        # 2. LPE Embedder
        self.LPE_embedder = nn.Sequential(
            nn.Linear(LPE_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )
        
        # 3. Struct Feature Encoders
        # A: small scalars (deg, self_loop, hop_sizes) -> 2 + hop_k
        self.enc_a = nn.Sequential(
            nn.Linear(2 + hop_k, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        # B: neighbor hist
        self.enc_b = nn.Sequential(
            nn.Linear(num_types, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        # C: dist rbf
        self.enc_c = nn.Sequential(
            nn.Linear(num_types, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        # D: graph-level (mask + counts) -> 2 * num_types
        self.enc_d = nn.Sequential(
            nn.Linear(2 * num_types, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )

        # Final Fuse
        # input: label + lpe + a + b + c + d = 6 * hidden
        self.fuser = nn.Sequential(
            nn.Linear(hidden * 6, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )

    def forward(self, labels, LPE, cond_struct, use_graph=True, train_mode=True, force_drop=False,force_drop_mask=None):
        """
        labels: (B,)
        LPE: (B, LPE_dim)
        cond_struct: (B, struct_dim)
        force_drop: bool, 如果为 True，强制将所有条件置零 (用于 CFG 推理的 uncond 分支)
        """
        batch_size = labels.shape[0]

        # --- 1. 生成 Drop Mask (Bias 修正的核心) ---
        if force_drop:
            drop_mask = torch.ones(batch_size, device=labels.device, dtype=torch.bool)
        elif force_drop_mask is not None: # <--- 优先使用外部传入的 mask
            drop_mask = force_drop_mask
        elif train_mode and self.dropout_prob > 0:
            drop_mask = torch.rand(batch_size, device=labels.device) < self.dropout_prob
        else:
            drop_mask = torch.zeros(batch_size, device=labels.device, dtype=torch.bool)

        # --- 2. Label Embedding ---
        lab_emb = self.label_embedder(labels, train_mode, force_drop_mask=drop_mask)

        # --- 3. 解析结构特征 ---
        n = self.num_types
        K = self.hop_k
        p = 0
        
        deg_self_hop = cond_struct[:, p:p+2+K]; p += 2+K
        nei_hist     = cond_struct[:, p:p+n];   p += n
        dist_rbf     = cond_struct[:, p:p+n];   p += n
        type_mask    = cond_struct[:, p:p+n];   p += n
        type_counts  = cond_struct[:, p:p+n];   p += n

        # Log1p 处理计数
        type_counts = torch.log1p(type_counts)

        # --- 4. 编码各部分特征 ---
        lpe_emb = self.LPE_embedder(LPE)
        a = self.enc_a(deg_self_hop)
        b = self.enc_b(nei_hist)
        c = self.enc_c(dist_rbf)

        if use_graph:
            d = self.enc_d(torch.cat([type_mask, type_counts], dim=1))
        else:
            d = torch.zeros_like(a)

        # --- 5. 应用 Drop Mask (处理 Bias 问题) ---
        # keep_mask: True 保留 (1), False 置零 (0)
        # 将 Bias 向量彻底抹零，防止推理偏差
        keep_mask = (~drop_mask).unsqueeze(1).type_as(lpe_emb)

        lpe_emb = lpe_emb * keep_mask
        a = a * keep_mask
        b = b * keep_mask
        c = c * keep_mask
        d = d * keep_mask

        # --- 6. 融合 ---
        out = self.fuser(torch.cat([lab_emb, lpe_emb, a, b, c, d], dim=1))
        return out
# ==========================================
# 2. Latent Diffusion Model Implementation
# ==========================================

class LatentDiffusion(pl.LightningModule):
    def __init__(self, model_config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        
        # --- 1. First Stage Model (VAE) ---
        self.scale_factor = model_config.get('scale_factor', 0.18215) # Latent scaling factor
        self.first_stage_config_path = model_config.get('first_stage_config_path')
        self.first_stage_ckpt_path = model_config.get('first_stage_ckpt_path')
        self.init_first_stage_from_ckpt(self.first_stage_config_path, self.first_stage_ckpt_path)
        
        # --- 2. Condition Encoder ---
        self.cond_encoder = StructCondEncoder(
            LPE_dim=model_config['LPE_dim'],
            num_types=model_config['num_types'],
            hop_k=model_config['hop_k'],
            hidden=model_config['hidden_size'],
            dropout_prob=model_config.get('cond_dropout_prob', 0.1)
        )
        
        # --- 3. Diffusion Model (DiT) ---
        # 注意: DiT 的 input_size 应该是 Latent 的分辨率
        # 如果 VAE 下采样倍率是 8 (128->16)，input_size 设为 16
        # in_channels 应该是 VAE 的 embed_dim (如 64)
        self.model = DiTImageDenoisor(
            input_size=model_config['latent_size'],  # e.g., 16
            patch_size=model_config.get('patch_size', 1), # e.g., 1 or 2
            in_channels=model_config['latent_channels'], # e.g., 64 (z_channels)
            hidden_size=model_config['hidden_size'],
            depth=model_config['depth'],
            num_heads=model_config['num_heads'],
            learn_sigma=False
        )
        
        # --- 4. Scheduler ---
        self.num_timesteps = model_config.get('num_train_timesteps', 1000)
        self.prediction_type = model_config.get('prediction_type', 'epsilon') # 'sample' predicts x0, 'epsilon' predicts noise
        
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_timesteps,
            beta_start=model_config.get('beta_start', 0.0001),
            beta_end=model_config.get('beta_end', 0.02),
            beta_schedule=model_config.get('beta_schedule', "linear"),
            prediction_type=self.prediction_type,
            clip_sample=model_config.get('clip_sample', False)
        )
        
        self.val_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_timesteps,
            beta_start=model_config.get('beta_start', 0.0001),
            beta_end=model_config.get('beta_end', 0.02),
            beta_schedule=model_config.get('beta_schedule', "linear"),
            prediction_type=self.prediction_type,
            clip_sample=model_config.get('clip_sample', False)
        )

    def init_first_stage_from_ckpt(self, config_path, ckpt_path):
        """初始化并加载 First Stage Model (VAE)"""
        print(f"Loading First Stage Model from {ckpt_path}...")
        
        # 1. Load config
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # 2. Init model
        # 假设 VAEModel 在 params 下
        vae_params = config['model']['params']
        self.first_stage_model = AutoencoderKL(**vae_params)#以字典形式传参
        
        # 3. Load weights
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        # 处理 state_dict 键名 (移除 'model.' 前缀等情况，视 pytorch lightning 保存格式而定)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
            
        # 如果 checkpoint 保存的是 Pl Lightning Module, 可能会有前缀
        # 这里直接加载，假设 key 匹配
        missing, unexpected = self.first_stage_model.load_state_dict(state_dict, strict=False)
        print(f"Restored VAE with missing keys: {missing} and unexpected keys: {unexpected}")
        
        # 4. Freeze
        self.first_stage_model.eval()
        self.first_stage_model.requires_grad_(False)
        
    @torch.no_grad()
    def encode_first_stage(self, x, batch):
        # For standard VAE (AutoencoderKL)
        posterior = self.first_stage_model.encode(x)
        z = posterior.sample()
        return z * self.scale_factor
        
    @torch.no_grad()
    def decode_first_stage(self, z, bath):
        z = 1. / self.scale_factor * z
        return self.first_stage_model.decode(z)

    def training_step(self, batch, batch_idx):
        # batch inputs
        # [x, node_labels, lpe, struct_features, name]
        # 1. 准备数据
        raw_image = batch["image"] 
        labels = batch["labelid"]
        LPE = batch["LPE"]
        cond_struct = batch["cond_struct"]
        
        processed_img = raw_image * 2.0 - 1.0 # 预处理到 [-1, 1]，假设 VAE 训练时也是这个范围
        # 1. Encode to Latent
        with torch.no_grad():
            z = self.encode_first_stage(processed_img, batch)
        
        # 2. Prepare Timesteps and Noise
        bsz = z.shape[0]
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device)
        noise = torch.randn_like(z)
        
        # 3. Add Noise
        z_noisy = self.noise_scheduler.add_noise(z, noise, t)
        
        # 4. Get Conditions
        cond_embedding = self.cond_encoder(labels, LPE, cond_struct, train_mode=True)
        
        # 5. Model Prediction
        # model inputs: x, t, condition
        model_output = self.model(z_noisy, t, cond_embedding)
        
        # 6. Loss Calculation
        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = z
        elif self.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(z, noise, t)
        else:
            raise ValueError(f"Unknown prediction type {self.prediction_type}")
            
        loss = F.mse_loss(model_output, target)
        
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        raw_image = batch["image"] 
        labels = batch["labelid"]
        LPE = batch["LPE"]
        cond_struct = batch["cond_struct"]
        
        processed_img = raw_image * 2.0 - 1.0
        with torch.no_grad():
            z = self.encode_first_stage(processed_img, batch)
            
        bsz = z.shape[0]
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device)
        noise = torch.randn_like(z)
        z_noisy = self.noise_scheduler.add_noise(z, noise, t)
        
        cond_embedding = self.cond_encoder(labels, LPE, cond_struct, train_mode=False)
        model_output = self.model(z_noisy, t, cond_embedding)
        
        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = z
            
        loss = F.mse_loss(model_output, target)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        
        # Visualization (Optional: visualize the first batch)
        if batch_idx == 0:
            self.visualize_results(batch, z, 0)
            
    @torch.no_grad()
    def sample(self, labels, lpe, cond_struct, num_inference_steps=50, guidance_scale=1.0,laten=False):
        # 0. Setup scheduler (DDIM)
        # Use a local copy or reset it
        self.val_scheduler.set_timesteps(num_inference_steps)
        
        bsz = labels.shape[0]
        
        # 1. Conditions
        # Cond
        cond_emb = self.cond_encoder(labels, lpe, cond_struct, train_mode=False, force_drop=False)
        # Uncond (force_drop=True)
        uncond_emb = self.cond_encoder(labels, lpe, cond_struct, train_mode=False, force_drop=True)

        # 2. Initial Latents
        # 假设 latent_size, latent_channels 在 model_config 中
        latent_h = self.model_config.get('latent_size', 16)
        latent_w = self.model_config.get('latent_size', 16)
        latent_c = self.model_config.get('latent_channels', 4)  # 对应 VAE z_channels
        
        latents = torch.randn((bsz, latent_c, latent_h, latent_w), device=self.device)
        
        # 3. Loop
        for t in self.val_scheduler.timesteps:
            # Predict
            t_batch = torch.full((bsz,), t, device=self.device, dtype=torch.long)
            
            # Predict Uncond
            noise_pred_uncond = self.model(latents, t_batch, uncond_emb)
            # Predict Cond
            noise_pred_cond = self.model(latents, t_batch, cond_emb)
            # CFG
            if guidance_scale > 1.0:
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            else:
                noise_pred = noise_pred_cond
            
            # Step
            latents = self.val_scheduler.step(noise_pred, t, latents).prev_sample
        if laten:
            return latents
        # 4. Decode
        recons = self.decode_first_stage(latents, None) # batch args ignored in new impl
        
        # Post-process (Scale back to [0,1])
        # decode_first_stage output is usually [-1, 1] or depends on VAE 
        # But here decode assumes z * 1/scale. 
        # Check standard LDM: vae decode output is roughly [-1, 1] if input was [-1, 1]
        x_vis = (recons + 1.0) / 2.0
        x_vis = torch.clamp(x_vis, 0.0, 1.0)
        return x_vis

    def visualize_results(self, batch, z_gt, batch_idx):
        labels = batch["labelid"]
        LPE = batch["LPE"]
        cond_struct = batch["cond_struct"]
        
        # 使用新的 sample 函数
        recons = self.sample(labels, LPE, cond_struct, num_inference_steps=50, guidance_scale=1.5)
        
        bsz = recons.shape[0]
        # Use GT images for comparison if available
        x_gt = batch["image"]
        
        # Save images
        save_dir = os.path.join(self.logger.log_dir, "test_visualizations")
        os.makedirs(save_dir, exist_ok=True)

        if self.training or  (self.trainer and self.trainer.state.stage == RunningStage.VALIDATING):
            # Training/Validation: Save a comparison grid (first 8)
            N = min(bsz, 8)
            x_gt_vis = x_gt[:N].cpu()
            recons_vis = recons[:N].cpu()
            comparison = torch.cat([x_gt_vis, recons_vis], dim=0) # [2N, C, H, W]
            save_path = os.path.join(save_dir, f"epoch_{self.current_epoch}_batch_{batch_idx}.png")
            save_image(comparison, save_path, nrow=N, normalize=False)
            
        elif self.trainer and self.trainer.state.stage == RunningStage.TESTING:
            # Testing: Save ALL images separated into GT and Pred folders
            gt_dir = os.path.join(save_dir, "gt")
            pred_dir = os.path.join(save_dir, "pred")
            os.makedirs(gt_dir, exist_ok=True)
            os.makedirs(pred_dir, exist_ok=True)
            
            # Use full batch
            x_gt_cpu = x_gt.cpu()
            recons_cpu = recons.cpu()
            
            for i in range(bsz):
                save_image(x_gt_cpu[i], os.path.join(gt_dir, f"batch_{batch_idx}_img_{i}_gt.png"), normalize=False)
                save_image(recons_cpu[i], os.path.join(pred_dir, f"batch_{batch_idx}_img_{i}_pred.png"), normalize=False)

    def test_step(self, batch, batch_idx):
        result = self.training_step(batch, batch_idx)
        self.log("test/loss", result, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        # Always visualize/save results in test mode
        self.visualize_results(batch, None, batch_idx)
        return result

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.model_config.get("lr", 1e-4),
            weight_decay=1e-2
        )
        max_epochs = self.trainer.max_epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5, 
                patience=50
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
            }
                }