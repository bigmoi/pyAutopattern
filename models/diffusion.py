import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from diffusers import DDPMScheduler, DDIMScheduler
from torchvision.utils import save_image
import os
import numpy as np

# 假设 DiTImageDenoisor 已经修改为接收 embedding 输入
# def forward(self, x, t, context_embedding): ...
from .DITdenoisor import DiTImageDenoisor 

# ==========================================
# 1. 辅助模块定义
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


class ScalePredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1) # 输出 1 个标量 (log scale)
        )

    def forward(self, x):
        return self.net(x)


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # pred 和 target 都需要是 [0, 1] 范围
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(1)
        dice = (2.0 * intersection + self.smooth) / (pred_flat.sum(1) + target_flat.sum(1) + self.smooth)
        return 1 - dice.mean()


# ==========================================
# 2. 主模型 LightningModule
# ==========================================

class DiffusionModel(pl.LightningModule):
    
    def __init__(self, model_config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        
        # --- A. 初始化组件 ---
        
        # 1. 共享条件编码器 (Y字的底部)
        self.cond_encoder = StructCondEncoder(
            LPE_dim=model_config["LPE_dim"], 
            num_types=model_config["num_types"], 
            hop_k=model_config["hop_k"], 
            hidden=model_config["hidden_size"], 
            dropout_prob=model_config.get("cond_dropout_prob", 0.1)
        )
        
        # 2. Scale 预测头 (Y字的左上分支)
        self.scale_predictor = ScalePredictor(
            input_dim=model_config["hidden_size"], 
            hidden_dim=128
        )
        
        # 3. DiT 主干 (Y字的右上分支)
        # 注意：DiT 需要修改为接收 embedding 作为条件输入
        self.dit = DiTImageDenoisor(
            input_size=model_config["input_size"],
            patch_size=model_config["patch_size"],
            in_channels=model_config["in_channels"],
            hidden_size=model_config["hidden_size"],
            depth=model_config["depth"],
            num_heads=model_config["num_heads"]
        )

        # 4. 损失函数
        self.soft_dice_loss = SoftDiceLoss()

        # 5. 调度器配置 (预测 x0)
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=model_config.get("num_train_timesteps", 1000),
            beta_start=model_config.get("beta_start", 0.0002),
            beta_end=model_config.get("beta_end", 0.03),  # 提高噪声强度，防止 x0 预测泄露
            beta_schedule=model_config.get("beta_schedule", "scaled_linear"),
            prediction_type=model_config.get("prediction_type", "sample"), 
            clip_sample=model_config.get("clip_sample", True)
        )

    def forward(self, x, t, embedding):
        """
        Forward 仅负责 DiT 部分的计算
        Embedding 需在外部计算好传入
        """
        return self.dit(x, t, embedding)

    def configure_optimizers(self):
        #同时优化三个部分的参数：DiT + Encoder + Predictor
        params = list(self.dit.parameters()) + \
                 list(self.cond_encoder.parameters()) + \
                 list(self.scale_predictor.parameters())
                 
        optimizer = torch.optim.AdamW(
            params, 
            lr=self.model_config["lr"], 
            weight_decay=1e-2
        )
        max_epochs = self.trainer.max_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs, # 周期长度
            eta_min=1e-6      # 最小 LR
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch", # 每个 Epoch 更新一次 LR
            }
                }

    def training_step(self, batch, batch_idx):
        # 1. 准备数据
        raw_image = batch["image"] 
        labels = batch["labelid"]
        lpe = batch["LPE"]
        cond_struct = batch["cond_struct"]
        
        # 目标 scale (取对数以稳定回归)
        target_scale = batch["scales"]
        target_log_scale = torch.log(target_scale + 1e-6)

        # 图像映射到 [-1, 1]
        clean_images = raw_image * 2.0 - 1.0

        # 2. 加噪
        noise = torch.randn_like(clean_images, device=self.device)
        bsz = clean_images.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device).long()
        noisy_images = self.noise_scheduler.add_noise(clean_images, noise, timesteps)

        # --- 3. 多任务前向传播 (Y字流) ---
        
        # 0.25 的概率丢弃条件
        dropout_prob = self.model_config.get("cond_dropout_prob", 0.1)
        bsz = raw_image.shape[0]
        # 生成一个 bool 向量: [True, False, True, ...]
        # True 代表要丢弃 (Uncond)
        current_drop_mask = torch.rand(bsz, device=self.device) < dropout_prob
        
        # Step 3.1: 共享编码 (Train mode = True, 开启随机 Dropout)
        # 这也是 Bias 修复生效的地方
        shared_embedding = self.cond_encoder(labels, lpe, cond_struct,
                                              train_mode=False,   # 关掉内部随机
                                            force_drop_mask=current_drop_mask # 传入外部 mask
                                            )
        
        # Step 3.2: 任务 A - Scale 预测
        pred_log_scale = self.scale_predictor(shared_embedding)
        
        # Step 3.3: 任务 B - 图像去噪 (使用共享 Embedding)
        # DiT 接收 shared_embedding，梯度会回传给 Encoder
        pred_x0 = self(noisy_images, timesteps, shared_embedding)

        # --- 4. 计算 Loss ---
        
        # Loss A: Scale Regression,只计算未丢弃样本的误差
        loss_scale_all = F.mse_loss(pred_log_scale, target_log_scale)
        keep_mask = (~current_drop_mask).float()
        loss_scale = (loss_scale_all * keep_mask).sum() / (keep_mask.sum() + 1e-6)
        # Loss B: Pixel Reconstruction
        loss_pixel = (pred_x0 - clean_images) ** 2
        
        # 加权 Mask: 强调白色区域
        weights = torch.ones_like(loss_pixel)
        weights[clean_images > 0] = 5.0
        
        # 时间步加权 (Min-SNR idea 简化版): t 越大(噪声越大)，权重稍微调低，避免模型在纯噪声阶段瞎猜
        # 简单线性衰减: 1.0 -> 0.1
        time_weights = (1.0 - timesteps / self.noise_scheduler.config.num_train_timesteps).view(-1, 1, 1, 1).clamp(min=0.1)
        
        loss_mse = (loss_pixel * weights * time_weights).mean()

        # Dice Loss (辅助监控，x0 模式下可用)
        pred_01 = (pred_x0 / 2.0 + 0.5).clamp(0, 1)
        target_01 = raw_image
        loss_dice = self.soft_dice_loss(pred_01, target_01)

        # --- 5. 总 Loss ---
        # Scale 权重 0.1，Dice 权重 0.8
        loss = loss_mse + 0.8 * loss_dice + 0.1 * loss_scale

        # Log
        self.log("train/loss", loss, prog_bar=True,on_epoch=True)
        self.log("train/mse", loss_mse, prog_bar=False)
        self.log("train/scale_mse", loss_scale, prog_bar=False)
        self.log("train/dice", loss_dice, prog_bar=False) # 关注这个指标
        
        return {"loss": loss, "model_output": pred_x0, "noisy_images": noisy_images}

    @torch.no_grad()
    def sample (self, labels, lpe, cond_struct, height=128, width=128, num_inference_steps=50, guidance_scale=1, guidance_rescale=0.7):
        """
        DiT 采样函数 (修复了之前混乱的逻辑)
        """
        scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
        scheduler.register_to_config(prediction_type="sample", clip_sample=True)
        scheduler.set_timesteps(num_inference_steps, device=self.device)

        batch_size = labels.shape[0]
        
        # 1. 准备条件 Embedding (Batch size = B)
        # Cond: force_drop=False
        cond_emb = self.cond_encoder(labels, lpe, cond_struct, train_mode=False, force_drop=False)
        # Uncond: force_drop=True (Bias 修正)
        uncond_emb = self.cond_encoder(labels, lpe, cond_struct, train_mode=False, force_drop=True)

        # 2. 初始噪声
        img = torch.randn((batch_size, self.model_config["in_channels"], height, width), device=self.device)

        # 3. 采样循环
        for t in scheduler.timesteps:
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            # Predict Uncond 这里的img实际上是当前的噪声样本
            pred_uncond = self(img, t_batch, uncond_emb)
            # Predict Cond
            pred_cond = self(img, t_batch, cond_emb)
            
            if guidance_scale > 1.0:
                # 标准 CFG 公式
                pred_cfg = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                
                pred_x0 = pred_cfg.clamp(-1.0, 1.0)
            else:
                pred_x0 = pred_cond

            # DDIM Step
            img = scheduler.step(pred_x0, t, img).prev_sample

        # 4. 后处理
        img = (img / 2 + 0.5).clamp(0, 1)
        binary_img = (img > 0.5).float()
        
        # 顺便返回预测的 Scale 看看准不准
        pred_log_scale = self.scale_predictor(cond_emb)
        pred_scale = torch.exp(pred_log_scale)
        
        return binary_img

    # ==========================================
    # 3. 可视化与测试钩子
    # ==========================================
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        step_to_log = 1000 # 每 500 step 存图
        if self.global_step > 0 and int(self.global_step) % step_to_log == 0:
            save_dir = os.path.join(self.logger.save_dir, "train_visualizations")
            os.makedirs(save_dir, exist_ok=True)
            self.eval()
            with torch.no_grad():
                x_gt = batch["image"][:4]
                labels = batch["labelid"][:4]
                lpe = batch["LPE"][:4]
                struct = batch["cond_struct"][:4]
                
                # 采样预览，使用50step较低质量，低的条件指导强度
                gen_images, _ = self.sample(labels, lpe, struct, num_inference_steps=20, guidance_scale=1.5)
                
                # 拼接对比: GT | Noisy(T) | Pred(Step) | Generated
                pred_current = (outputs["model_output"][:4] / 2.0 + 0.5).clamp(0, 1)
                noise_img = (outputs["noisy_images"][:4] / 2.0 + 0.5).clamp(0, 1)
                comparison = torch.cat([x_gt, noise_img, pred_current, gen_images], dim=0)
                filename = f"step_{self.global_step:06d}.png"
                save_image(comparison, os.path.join(save_dir, filename), nrow=4, padding=2)
            self.train()

    def test_step(self, batch, batch_idx):
            # 1. 复用 training_step 的逻辑
            # 注意：training_step 返回的是 {"loss": loss, "model_output": ..., "noisy_images": ...}
            out = self.training_step(batch, batch_idx)
            
            # 2. 记录 Loss
            loss = out["loss"]
            self.log("test/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
            
            # 3. 【关键】必须返回整个 out 字典
            # 这样后面的钩子函数才能拿到 noisy_images 和 model_output
            return out

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        """
        在每个测试 Batch 结束后执行：
        取前 n 张图，生成采样结果，并保存对比图。
        """
        # 设置每个 batch 可视化的数量
        n_vis = 16  
        # 防止 batch size 小于 n_vis
        n_vis = min(n_vis, batch["image"].shape[0])
        
        # 设置保存路径
        save_dir = os.path.join(self.logger.save_dir, "test_visualizations")
        os.makedirs(save_dir, exist_ok=True)

        # 切换到 eval 模式 (sample 需要)
        # 注意：on_test_batch_end 默认就在 torch.no_grad() 环境下吗？
        # PyTorch Lightning 通常会自动处理，但显式声明更安全
        self.eval()
        
        with torch.no_grad():
            # ---------------------------
            # 1. 准备数据 (取前 n 张)
            # ---------------------------
            x_gt = batch["image"][:n_vis]
            labels = batch["labelid"][:n_vis]
            lpe = batch["LPE"][:n_vis]
            cond_struct = batch["cond_struct"][:n_vis]
            scale_gt = batch["scales"][:n_vis]

            # ---------------------------
            # 2. 执行生成 (Sampling)
            # ---------------------------
            gen_images, pred_scale_val = self.sample(
                labels, lpe, cond_struct, 
                num_inference_steps=50, 
                guidance_scale=1.0
            )
            # ---------------------------
            # 可选：记录 Scale 预测对比日志
            # ---------------------------
            # scale_pred = pred_scale_val.flatten()
            # log_lines = [f"Batch {batch_idx:04d} Scale Analysis:"]
            # log_lines.append(f"{'Idx':<5} | {'GT Scale':<10} | {'Pred Scale':<10} | {'Diff':<10} | {'Error %':<10}")
            # log_lines.append("-" * 55)
            # for i in range(n_vis):
            #     gt_val = scale_gt[i].item()
            #     pred_val = scale_pred[i].item()
            #     diff = abs(gt_val - pred_val)
            #     err_percent = (diff / (gt_val + 1e-6)) * 100
                
            #     log_lines.append(f"{i:<5} | {gt_val:.4f}     | {pred_val:.4f}     | {diff:.4f}     | {err_percent:.2f}%")
                        
            # # . 保存到 txt 文件 (方便事后分析)
            # txt_filename = f"batch_{batch_idx:04d}_scales.txt"
            # with open(os.path.join(save_dir, txt_filename), "w") as f:
            #     f.write("\n".join(log_lines))


            # ---------------------------
            # 3. 准备对比图 (从 outputs 获取中间结果)
            # ---------------------------
            # outputs 就是 test_step 返回的字典
            
            # A. 噪声输入图 
            # 反归一化: [-1, 1] -> [0, 1]
            noisy_vis = (outputs["noisy_images"][:n_vis] / 2.0 + 0.5).clamp(0, 1)

            # B. 单步预测图 (One-step Prediction x0)
            pred_vis = (outputs["model_output"][:n_vis] / 2.0 + 0.5).clamp(0, 1)

            # C. 生成图 (Generated from pure noise)
            # sample 函数内部已经做过归一化和二值化，直接用即可
            # 如果 sample 返回的是 0/1 二值图，直接可视化就是黑白
            
            # ---------------------------
            # 4. 拼接与保存
            # ---------------------------
            # 拼接顺序：GT (真实) | Noisy (加噪) | Pred (单步去噪) | Gen (完全生成)
            # dim=0 表示垂直拼接 (行与行堆叠)，dim=3 表示水平拼接
            # 这里我们把它们拼成一个大网格
            comparison = torch.cat([x_gt, noisy_vis, pred_vis, gen_images], dim=0)
            
            # 文件名带上 batch_idx 方便区分
            filename = f"batch_{batch_idx:04d}_vis.png"
            save_path = os.path.join(save_dir, filename)
            
            # nrow=n_vis 表示每一行显示 n_vis 张图片
            save_image(comparison, save_path, nrow=n_vis, padding=2)
            
        # 恢复训练模式 ( test 阶段，但为了逻辑严谨)
        self.train()