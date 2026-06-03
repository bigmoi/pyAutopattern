import torch
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import os
# 假设你的 StructCondEncoder 在 models.encoders 文件夹里
from .diffusion import StructCondEncoder
# 为了演示，假设它就在同一个文件或已导入

# ==========================================
# ResNet Block (保持不变)
# ==========================================
class ScaleResBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, dropout=0.1):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        
        # Pre-Norm + Linear + SiLU
        self.norm1 = nn.LayerNorm(in_channels)
        self.linear1 = nn.Linear(in_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(out_channels, out_channels)
        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Linear(in_channels, out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.linear1(self.act(self.norm1(x)))
        h = self.linear2(self.dropout(self.act(self.norm2(h))))
        return self.shortcut(x) + h

#===========================================
#loss function
#===========================================
class HybridMapELoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.SmoothL1Loss()
        self.alpha = alpha # 控制 MSE 和 MAPE 的权重

    def forward(self, pred_log, target_log):
        # 1. 基础 MSE Loss (保证数值收敛)
        loss_mse = self.l1(pred_log, target_log)
        
        # 2. 相对误差 Loss (MAPE 近似)
        # 还原回物理尺度
        pred = torch.exp(pred_log)
        target = torch.exp(target_log)
        
        # 计算相对误差：|pred - target| / (target + epsilon)
        # 这种 Loss 会疯狂惩罚那些 target 很小但预测错的样本
        loss_mape = torch.mean(torch.abs(pred - target) / (target + 1e-4))
        
        # 3. 组合
        return loss_mse + self.alpha * loss_mape
# ==========================================
# 辅助函数：从 Mask 和 Scale 还原物理尺寸，
# todo: 应该放在 utils 里
# ==========================================
def get_physical_size_from_mask(mask_tensor, pred_scale, threshold=0.5):
    """
    从生成的 mask 和预测的 scale 还原物理尺寸。
    
    Args:
        mask_tensor: [1, H, W] 或 [H, W] 的概率图/二值图
        pred_scale: 预测出的缩放比例 (float)
        threshold: 二值化阈值
        
    Returns:
        (phys_width, phys_height): 物理宽度, 物理高度
    """
    # 1. 确保是二值 mask (0 或 1)
    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor.squeeze(0)
    
    binary_mask = (mask_tensor > threshold).int()
    
    # 2. 寻找像素级包围框 (Find non-zero indices)
    # torch.nonzero 返回 [N, 2] -> (y, x)
    points = torch.nonzero(binary_mask)
    
    if len(points) == 0:
        return 0.0, 0.0
    
    # 获取最小和最大坐标
    min_y = torch.min(points[:, 0]).item()
    max_y = torch.max(points[:, 0]).item()
    min_x = torch.min(points[:, 1]).item()
    max_x = torch.max(points[:, 1]).item()
    
    # 3. 计算像素尺寸 (+1 是因为坐标是包含首尾的)
    pixel_width = max_x - min_x
    pixel_height = max_y - min_y
    
    # 实际上为了精确覆盖，通常认为是 (max - min + 1)
    # 但考虑到边缘抗锯齿，如果 mask 是软的，直接减可能更接近几何中心距离
    # 这里建议用 max - min 即可，或者更精细的加权计算
    pixel_w = max_x - min_x + 1
    pixel_h = max_y - min_y + 1
    
    # 4. 还原物理尺寸
    # 公式：物理长度 = 像素长度 / Scale
    phys_width = pixel_w / pred_scale
    phys_height = pixel_h / pred_scale
    
    return phys_width, phys_height

# ==========================================
#  集成 StructCondEncoder 的 Scale Regressor
# ==========================================

class IntegratedScaleRegressor(pl.LightningModule):
    def __init__(
        self, 
        model_config: dict
    ):  
        super().__init__()
        self.save_hyperparameters()
        self.model_config = model_config
        # ---------------------------------------------------
        # A. 复用条件编码器 (作为特征提取前端)
        # ---------------------------------------------------
        # 强制把 encoder 的 dropout 设为 0
        # 因为回归任务需要稳定性，不需要做 unconditional dropout
        dropout_prob=model_config.get("cond_dropout_prob", 0.0)
        
        self.encoder = StructCondEncoder(
            LPE_dim=model_config["LPE_dim"], 
            num_types=model_config["num_types"], 
            hop_k=model_config["hop_k"], 
            hidden=model_config["hidden_size"], 
            dropout_prob=0.0  # <--- 强制关闭 dropout
            )

        # 获取 Encoder 的输出维度 (通常就是 hidden_size)
        encoder_out_dim = model_config["hidden_size"]

        # ---------------------------------------------------
        # B. 适配层 (Encoder -> ResNet)
        # ---------------------------------------------------
        # total_in_dim = encoder_out_dim + model_config["num_types"] # 额外添加原始类别条件
        self.adapter = nn.Sequential(
            nn.Linear(encoder_out_dim, model_config["hidden_size"]),
            nn.SiLU()
        )
        hidden_dim = model_config["hidden_size"]
        num_layers = model_config["num_layers"]
        # ---------------------------------------------------
        # C. 残差骨干网络 (Res-MLP 后端)
        # ---------------------------------------------------
        self.backbone = nn.Sequential(*[
            ScaleResBlock(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                dropout=dropout_prob
            )
            for _ in range(num_layers)
        ])

        # ---------------------------------------------------
        # D. 输出头
        # ---------------------------------------------------
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1) # Log Scale
        )
        
        self.loss_fn = HybridMapELoss(alpha=1.0)

    def forward(self, labelids, LPE, cond_struct):
        # 1. 使用复用的 Encoder 提取特征
        # 注意：train_mode=False, force_drop=False 
        # 我们希望回归模型永远看到完整的条件，不要进行 mask
        embedding = self.encoder(
            labels=labelids, 
            LPE=LPE, 
            cond_struct=cond_struct, 
            use_graph=True, 
            train_mode=False, # <--- 关键：关掉内部的随机 Dropout
            force_drop=False  # <--- 关键：不要丢弃条件
        )
        # embedding = torch.cat([embedding, cond_struct[:, -self.model_config["num_types"]:]], dim=1)# 拼接原始类别数据
        # 2. 进入 ResNet 回归网络
        x = self.adapter(embedding)
        # 简单的数据增强：训练时加入微小噪声以增强鲁棒性
        if self.training:
            noise = torch.randn_like(x) * 0.04  # 强度可调 
            x = x + noise

        x = self.backbone(x)
        log_scale = self.head(x)
        
        return log_scale

    def training_step(self, batch, batch_idx):
        
        y_log_pred = self(
            labelids=batch["labelid"], 
            LPE=batch["LPE"], 
            cond_struct=batch["cond_struct"]
        ).squeeze()

        y_log_target = torch.log(batch["scales"].float() + 1e-6).squeeze()
            
        loss = self.loss_fn(y_log_pred, y_log_target)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        y_log_pred = self(
            labelids=batch["labelid"], 
            LPE=batch["LPE"], 
            cond_struct=batch["cond_struct"]
        ).squeeze()
        y_log_target = torch.log(batch["scales"].float() + 1e-6).squeeze()
        
        loss = self.loss_fn(y_log_pred, y_log_target)
        self.log("test/loss", loss, prog_bar=True)
        return loss
    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
       # 设置保存间隔 (1 表示每个 batch 都保存，调试时建议设为 1)
        log_interval = 1 
        
        if batch_idx % log_interval == 0:
            # 1. 准备保存目录
            save_dir = os.path.join(self.logger.save_dir, "scale_test_analysis")
            os.makedirs(save_dir, exist_ok=True)

            # 2. 获取预测值 (需要切到 eval 模式并关闭梯度)
            self.eval()
            with torch.no_grad():
                # 复用 forward 逻辑
                y_log_pred = self(
                    labelids=batch["labelid"], 
                    LPE=batch["LPE"], 
                    cond_struct=batch["cond_struct"]
                ).squeeze()
                
                # 获取真实值 (Log space)
                y_log_target = torch.log(batch["scales"].float() + 1e-6).squeeze()
                
                # --- 还原回物理尺度 (Physical Scale) ---
                pred_scales = torch.exp(y_log_pred)
                target_scales = torch.exp(y_log_target)
                
                # 转 numpy 方便格式化
                pred_np = pred_scales.cpu().numpy()
                target_np = target_scales.cpu().numpy()
            
            # 3. 构建报表内容
            log_lines = [f"Batch {batch_idx:04d} Scale Prediction Report:"]
            # 表头格式化
            header = f"{'Idx':<5}|{'id':<5} | {'GT Scale':<10} | {'Pred Scale':<10} | {'Diff':<10} | {'Error %':<10}"
            log_lines.append(header)
            log_lines.append("-" * len(header))

            # 遍历 Batch 中的每个样本
            # 处理 batch_size=1 的情况 (squeeze 后可能是 0-d tensor)
            if pred_np.ndim == 0:
                pred_np = pred_np.reshape(1)
                target_np = target_np.reshape(1)

            for i in range(len(pred_np)):
                gt = target_np[i]
                pred = pred_np[i]
                diff = pred - gt
                # 计算相对误差 %
                err_pct = (abs(diff) / (gt + 1e-6)) * 100
                
                log_lines.append(f"{i:<5} |{batch['labelid'][i]:<5}| {gt:<10.4f} | {pred:<10.4f} | {diff:<10.4f} | {err_pct:<10.2f}%")
            
            # 4. 底部增加 Batch 级统计
            mae = np.mean(np.abs(pred_np - target_np))
            mape = np.mean(np.abs((pred_np - target_np) / (target_np + 1e-6))) * 100
            
            log_lines.append("-" * len(header))
            log_lines.append(f"Batch Summary -> Mean Absolute Error (MAE): {mae:.4f}")
            log_lines.append(f"Batch Summary -> Mean MAPE: {mape:.2f}%")

            # 5. 写入文件
            log_content = "\n".join(log_lines)
            txt_filename = f"batch_{batch_idx:04d}_analysis.txt"
            
            with open(os.path.join(save_dir, txt_filename), "w", encoding='utf-8') as f:
                f.write(log_content)
                
            # (可选) 打印该 Batch 的 MAPE 到控制台，实时监控
            # print(f"[Batch {batch_idx}] Saved analysis. MAPE: {mape:.2f}%")

        # 恢复训练状态 (尽管是在 test 阶段，保持状态一致性是个好习惯)
        self.train()
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.model_config.get("lr", 1.0e-4), weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            # 【关键】这里告诉 Lightning 监控哪个指标
            "monitor": "train/loss", 
            # 告诉 Lightning 这个调度器是每个 Epoch 检查一次，还是每个 Step 检查一次
            # 对于 ReduceLROnPlateau，通常是 'epoch'
            "interval": "epoch",
            "frequency": 1
        }
    }