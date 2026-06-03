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
        
        # --- B. 基于 LPE 的相似度 解决多袖子对多袖子问题---
        lpe_abs = torch.abs(lpe)
        sim_matrix = -torch.cdist(lpe_abs, lpe_abs) 
        sim_masked = sim_matrix + (1.0 - final_mask) * -1e6
        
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
        
        # 还原空间维度
        side = int(math.sqrt(D // 4)) # 假设 channels=4, 比如 1024->16x16
        x_spatial = x.reshape(B_nodes, 4, side, side)
        
        # 几何翻转 (Flip Width)，将graph中的每个结点的图像翻转
        x_flipped_spatial = torch.flip(x_spatial, dims=[-1])
        x_flipped_flat = x_flipped_spatial.reshape(B_nodes, -1)
        
        # 将翻转后的输入，也通过 Stem 编码
        # 这样 h_flipped_ref 就代表了"如果输入图片翻转了，它的特征应该长什么样"
        # 注意：这里我们让 LPE 保持不变，因为我们希望找到"位置对应"的特征
        h_flipped_ref = self.stem(torch.cat([x_flipped_flat, lpe], dim=-1))

        # ==========================================
        # GAT编码流程
        # ==========================================
        h = self.stem(torch.cat([x, lpe], dim=-1))
        
        for layer in self.layers:
            h = layer(h, edge_index)
            
        # ==========================================
        # 对称交换
        # ==========================================
        # 传入 h (当前状态) 和 h_flipped_ref (翻转的参考库)
        h_mirror = self.mirror_exchanger(h, h_flipped_ref, lpe, batch_index, labelid)
        
        # 4. 融合
        concat_feat = torch.cat([h, h_mirror], dim=-1)
        #这个gate表示融合的强度，决定了多少信息来自镜像特征，可学习的fusion_gate来实现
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
        # self.ldm = LatentDiffusion.load_from_checkpoint(model_config['ldm_ckpt_path'])
        
        # 兼容性修改：如果 model_config 中没有 ldm_ckpt_path (如加载嵌套模型时)，则直接实例化
        if 'ldm_ckpt_path' in model_config:
            self.ldm = LatentDiffusion.load_from_checkpoint(model_config['ldm_ckpt_path'])
        else:
            # 这种情况下，我们假设 LatentDiffusion 的权重会随着 RefinedLatentDiffusion 本身的 checkpoint 被加载
            # 所以这里只需要初始化结构
            print("[Info] Initializing LatentDiffusion structure without pre-loading checkpoint (expecting weights in parent state_dict).")
            self.ldm = LatentDiffusion(model_config)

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
        loss = loss_mask + 1*loss_keep
        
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
    def sample(self, labelid, LPE, cond_struct, num_inference_steps=50, guidance_scale=1.5, gnn_guidance_scale=.2):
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

            # Step: 得到当前预测的 xt-1 (z_pred_x0)
            step_output = self.ldm.val_scheduler.step(noise_pred, t, z)
            z_prev = step_output.prev_sample
            z_pred_x0 = step_output.pred_original_sample 
            
            # --- B. GNN 结构引导 (Structure Intervention) ---
            # 策略：只在中间阶段 (图像成形期) 介入
            progress = i / len(timesteps)
            
            if 0.2 <= progress <= 0.9:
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
    # 在 RefinedLatentDiffusion 类中添加
    @torch.no_grad()
    def verify_symmetry_matching(self, batch, batch_idx, save_dir):
        """
        可视化证明：画出对称点的匹配连线
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        # 1. 获取输入数据
        h = batch.x # 或者是 dummy input，因为计算 attn 只需要 label 和 LPE
        lpe = batch.LPE
        labelid = batch.labelid
        batch_index = batch.batch
        
        # 2. 手动运行 SemanticSymmetryExchange 的核心逻辑 (复刻 forward 的前半部分)
        exchanger = self.refiner.mirror_exchanger
        
        # --- 复刻开始 ---
        target_labels = exchanger.symmetry_lookup[labelid]
        semantic_mask = (labelid.unsqueeze(0) == target_labels.unsqueeze(1)).float()
        has_partner = (target_labels != -1).float().unsqueeze(1)
        semantic_mask = semantic_mask * has_partner
        batch_mask = (batch_index.unsqueeze(0) == batch_index.unsqueeze(1)).float()
        final_mask = semantic_mask * batch_mask
        
        lpe_abs = torch.abs(lpe)
        sim_matrix = -torch.cdist(lpe_abs, lpe_abs) 
        sim_masked = sim_matrix + (1.0 - final_mask) * -1e6
        
        attn_row = F.softmax(sim_masked / exchanger.temperature, dim=-1)
        attn_col = F.softmax(sim_masked / exchanger.temperature, dim=0)
        attn = attn_row * attn_col
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 3. 验证与可视化：按类别对进行详细分析
        mask_first_graph = (batch_index == 0)
        
        # 提取第一个图的数据子集
        attn_sub = attn[mask_first_graph][:, mask_first_graph].cpu().numpy()
        labels_sub = labelid[mask_first_graph].cpu().numpy()
        
        # 统计变量
        category_stats = {} # { "6->8": {'corr': 0, 'total': 0} }
        
        # Global Accuracy Check
        max_scores, max_indices = torch.max(attn[mask_first_graph][:, mask_first_graph], dim=1)
        
        for i, matched_idx in enumerate(max_indices):
            src_lbl = labels_sub[i]
            tgt_lbl = labels_sub[matched_idx.item()]
            expected_tgt = exchanger.symmetry_lookup[src_lbl].item()
            
            if expected_tgt != -1:
                pair_key = f"{src_lbl}->{expected_tgt}"
                if pair_key not in category_stats:
                    category_stats[pair_key] = {'corr': 0, 'total': 0}
                
                category_stats[pair_key]['total'] += 1
                if tgt_lbl == expected_tgt:
                    category_stats[pair_key]['corr'] += 1

        # 打印详细统计报告
        print(f"\n[Symmetry Verification Report - Batch {batch_idx}]")
        for key, stats in category_stats.items():
            acc = stats['corr'] / (stats['total'] + 1e-8) * 100
            print(f"  Pair {key}: {acc:.2f}% ({stats['corr']}/{stats['total']})")
            
        # 4. 循环可视化所有存在的对称对
        # 获取所有存在的对称关系 (去重)
        existing_pairs = list(category_stats.keys())
        
        # 限制绘图数量，防止过多
        import matplotlib
        matplotlib.use('Agg') # 关键：强制使用非交互式后端，防止多线程崩溃
        import matplotlib.pyplot as plt
        import numpy as np
        
        plot_count = 0

        for pair_key in existing_pairs:
            src_cls_str, tgt_cls_str = pair_key.split('->')
            src_cls, tgt_cls = int(src_cls_str), int(tgt_cls_str)
            
            # 找到对应节点的索引
            src_indices = np.where(labels_sub == src_cls)[0]
            tgt_indices = np.where(labels_sub == tgt_cls)[0]
            
            if len(src_indices) == 0 or len(tgt_indices) == 0:
                continue
                
            # 提取子矩阵 [N_src, N_tgt]
            # 注意：attn_sub 是 [Total, Total]，我们需要是用 src 行，tgt 列
            sub_matrix = attn_sub[np.ix_(src_indices, tgt_indices)]
            
            plt.figure(figsize=(6, 5))
            plt.imshow(sub_matrix, cmap='viridis', aspect='auto', interpolation='nearest')
            plt.colorbar(label='Attention')
            plt.title(f"Symmetry: Class {src_cls} -> Class {tgt_cls}")
            plt.xlabel(f"Target Nodes (Class {tgt_cls})")
            plt.ylabel(f"Source Nodes (Class {src_cls})")
            plt.tight_layout()
            
            # 保存
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, f"heatmap_b{batch_idx}_{src_cls}_{tgt_cls}.png"))
            plt.close()
            
            plot_count += 1
            if plot_count >= 5: # 最多画5张，避免太慢
                break

        # 提取第一个图的节点索引
        node_indices = torch.where(mask_first_graph)[0].cpu().numpy()
        
        # 提取attn子矩阵
        attn_sub = attn[mask_first_graph][:, mask_first_graph].cpu().numpy()
        labels_sub = labelid[mask_first_graph].cpu().numpy()
        
        # 为了清晰，我们只挑一对对称部件来画，比如 左袖(8) <-> 右袖(6)
        src_indices = np.where(labels_sub == 8)[0] # 左袖节点 (Source)
        tgt_indices = np.where(labels_sub == 6)[0] # 右袖节点 (Target)
        
        if len(src_indices) == 0 or len(tgt_indices) == 0:
            print("当前图没有左袖或右袖，跳过验证。")
            return

        # 获取第一个图的图像 (用于背景绘制)
        # 假设 batch.image 是 [Total_Nodes, C, H, W]，为了画图我们需要拼回去吗？
        # 实际上我们不需要画图，我们画节点位置即可，或者画 Attention 矩阵本身
        
        plt.figure(figsize=(10, 8))
        plt.imshow(attn_sub, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Attention Weight')
        plt.title(f"Symmetry Attention Matrix (Graph {batch_idx})\nBlock diagonal structure indicates semantic matching")
        plt.xlabel("Target Node Index")
        plt.ylabel("Source Node Index")
        
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"verification_heatmap_{batch_idx}.png"))
        plt.close()
        
        # 4. 生成 Top-1 匹配准确率文本报告
        # 对于源节点 i，它概率最大的匹配对象 j，是不是真的拥有目标 label？
        correct_matches = 0
        total_queries = 0
        
        max_scores, max_indices = torch.max(attn[mask_first_graph][:, mask_first_graph], dim=1)
        
        for i, matched_idx in enumerate(max_indices):
            src_lbl = labels_sub[i]
            tgt_lbl = labels_sub[matched_idx.item()]
            expected_tgt = exchanger.symmetry_lookup[src_lbl].item()
            
            if expected_tgt != -1: # 只统计有对称定义的点
                total_queries += 1
                if tgt_lbl == expected_tgt:
                    correct_matches += 1
        
        acc = correct_matches / (total_queries + 1e-8)
        print(f"[Symmetry Verification] Batch {batch_idx}: Semantic Matching Accuracy = {acc*100:.2f}%")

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
        if batch_idx%5== 0:
            self.verify_symmetry_matching(batch, batch_idx, save_dir=os.path.join(self.logger.log_dir, "symmetry_check"))
            
    def visualize_results(self, batch, batch_idx, tag="val", steps=50):
        # 提取第一个样本 (Graph)
        # Check pytorch geometric batch handling
        # We need to slice the first graph from the batch
        
        raw_image = batch.image
        LPE = batch.LPE
        labelid = batch.labelid
        # 简单起见，对整个 Batch 采样，然后只存一部分
        # 采样
        samples = self.sample(labelid, LPE, batch, num_inference_steps=steps, guidance_scale=2.5, gnn_guidance_scale=0.05)
        # GT
        gt_images = raw_image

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