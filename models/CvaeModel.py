import torch.nn.functional as F
import torch
import torch.nn as nn
import pytorch_lightning as pl
from .basevae import Encoder, Decoder
import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib
matplotlib.use("Agg")

import numpy as np
from scipy.ndimage import label as cc_label
class DiagonalGaussianDistribution(object):
    def __init__(self, parameters, deterministic=False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -8.0, 8.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean).to(
                device=self.parameters.device
            )

    def sample(self):
        x = self.mean + self.std * torch.randn(self.mean.shape).to(
            device=self.parameters.device
        )
        return x

    def kl(self, other=None):
        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=[1],
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=[1],
                )

    def nll(self, sample, dims=[1]):
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self):
        return self.mean


class LabelEmbedder(torch.nn.Module):
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        # CFG 需要一个额外的 embedding 用于表示 "unconditional" (null) 状态
        # 通常索引设为 num_classes
        self.use_cfg_embedding = dropout_prob > 0
        self.embedding_table = torch.nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def forward(self, labels, train, force_drop_mask=None):
        """
        force_drop_mask: BoolTensor, True 表示该样本需要被丢弃
        """
        use_dropout = self.dropout_prob > 0
        
        # 决定哪些样本需要丢弃 (变为 unconditional)
        if force_drop_mask is not None:
            drop_ids = force_drop_mask
        elif train and use_dropout:
            # 内部随机生成 mask
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = torch.zeros(labels.shape[0], device=labels.device, dtype=torch.bool)

        # 将需要丢弃的 label 索引替换为 num_classes (即 null token)
        # 注意：这里假设 null token 的索引是 self.num_classes
        labels = torch.where(drop_ids, torch.tensor(self.num_classes, device=labels.device), labels)
        
        embeddings = self.embedding_table(labels)
        return embeddings

class StructCondEncoder(nn.Module):
    def __init__(self,LPE_dim: int, num_types: int, hop_k: int, hidden: int,dropout_prob: float = 0.1):
        super().__init__()
        self.num_types = num_types
        self.hop_k = hop_k
        self.dropout_prob = dropout_prob  # [新增] 接收 dropout 概率
        #orangenal condition embedder
        self.label_embedder = LabelEmbedder(num_types, hidden, dropout_prob)
        self.LPE_embedder= torch.nn.Sequential(
            torch.nn.Linear(LPE_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden)
        )
        # A: small scalars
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
        # D: graph-level (mask+counts)
        self.enc_d = nn.Sequential(
            nn.Linear(2 * num_types, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )

        # final fuse
        self.fuser = nn.Sequential(
            nn.Linear(hidden * 6, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )

    def forward(self, lable,LPE,cond_struct: torch.Tensor, use_graph=True, train_mode=True):
        """
        cond_struct: (N, 1+1+K+4*num_types)  #61 维结构
        """
        # 1. 生成全局丢弃掩码 (Joint Dropout Mask)
        # 如果处于训练模式且设置了概率，则随机生成；否则不丢弃
        if train_mode and self.dropout_prob > 0:
            # 生成 shape 为 [Batch_size] 的布尔掩码
            # True 代表丢弃 (Unconditional), False 代表保留 (Conditional)
            drop_mask = torch.rand(lable.shape[0], device=lable.device) < self.dropout_prob
        else:
            drop_mask = torch.zeros(lable.shape[0], device=lable.device, dtype=torch.bool)

        # 2. 处理 Label Embedding (将 drop_mask 传进去)
        # 被丢弃的 label 会变成可学习的 Null Embedding
        lab_emb = self.label_embedder(lable, train_mode, force_drop_mask=drop_mask)
        # 3. 处理结构条件
        n = self.num_types
        K = self.hop_k
        # slices
        p = 0
        deg_self_hop = cond_struct[:, p:p+2+K]; p += 2+K
        nei_hist      = cond_struct[:, p:p+n];  p += n
        dist_rbf      = cond_struct[:, p:p+n];  p += n
        type_mask     = cond_struct[:, p:p+n];  p += n
        type_counts   = cond_struct[:, p:p+n];  p += n

        # counts 做 log1p 处理 将数据中的极端值压缩一下
        type_counts = torch.log1p(type_counts)

        # lab_emb=self.label_embedder(lable, False)  # (B, hidden_size)
        lpe_emb = self.LPE_embedder(LPE)  # (B, hidden_size)
        a = self.enc_a(deg_self_hop)
        b = self.enc_b(nei_hist)
        c = self.enc_c(dist_rbf)

        if use_graph:
            d = self.enc_d(torch.cat([type_mask, type_counts], dim=1))
        else:
            d = torch.zeros_like(a)

        # 4. [核心] 对结构特征应用 Mask
        # 将 drop_mask 扩展维度以便广播: [B] -> [B, 1]
        # keep_mask: True 的地方保留 (1), False 的地方置零 (0)
        keep_mask = (~drop_mask).unsqueeze(1).type_as(lpe_emb)

        # 如果对应的样本被 drop 了，这里所有的结构特征都被置为 0
        # 这样模型就被迫只看 LabelEmbedder 的 Null Token，或者是纯粹的先验
        lpe_emb = lpe_emb * keep_mask
        a = a * keep_mask
        b = b * keep_mask
        c = c * keep_mask
        d = d * keep_mask

        out = self.fuser(torch.cat([lab_emb,lpe_emb,a, b, c, d], dim=1))
        return out

class CVAEModel(pl.LightningModule):
    def __init__(self,model_config: dict):
        super().__init__()
        # 初始化 CVAE 模型的各个组件，根据 model_config 配置
        # 例如，编码器、解码器等
        self.mc = model_config
        self.lr = model_config.get("lr", 1e-4)
        self.embed_dim = model_config.get("embed_dim", 256)
        self.ch_mult = model_config.get("ch_mult", [1, 2, 2,4])
        self.resolution = model_config.get("resolution", 128)
        self.kl_weight = model_config.get("kl_weight", 1e-6)
        self.encoder = Encoder(ch=model_config.get("ch", 64),
                                ch_mult=self.ch_mult,
                                z_channels=self.embed_dim,
                                  resolution=self.resolution,
                                  in_channels=model_config.get("in_channels",1))
        self.decoder = Decoder(ch=model_config.get("ch", 64),
                               ch_mult=self.ch_mult,
                                z_channels=self.embed_dim,
                                  resolution=self.resolution,
                                  in_channels=model_config.get("in_channels",1),
                                  out_ch=model_config.get("out_ch",1))
      
        # Calculate feature map dimensions
        ds_steps = len(self.ch_mult) - 1
        self.feat_h = self.resolution // (2 ** ds_steps)
        self.feat_w = self.resolution // (2 ** ds_steps)
        self.feat_c = 2 * self.embed_dim # Encoder outputs 2*z_channels
        
        flat_feat_dim = self.feat_c * self.feat_h * self.feat_w
        hidden_size = model_config["hidden_size"]

        dropout_prob = model_config.get("cond_dropout_prob", 0.1)
        # MLP for Prior (学习先验网络)
        # 输入：条件 y (cond_dim)
        # 输出：先验分布的参数 (2 * embed_dim) -> mean, logvar
        self.fc_prior = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, 2 * self.embed_dim)
        )
        # MLP for Encoder
        self.fc_encode = torch.nn.Sequential(
            torch.nn.Linear(flat_feat_dim + hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, 2 * self.embed_dim)
        )
        
        # MLP for Decoder
        self.fc_decode = torch.nn.Sequential(
            torch.nn.Linear(self.embed_dim + hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, self.embed_dim * self.feat_h * self.feat_w)
        )

        #new! 添加结构条件编码器
        self.condiemb= StructCondEncoder(
            LPE_dim=model_config["LPE_dim"],
            num_types=model_config["num_types"], 
            hop_k=model_config["struct_hop_k"],
            hidden=model_config["hidden_size"],
            dropout_prob=dropout_prob  # <--- 传入 dropout 概率
        )

         # 计算先验分布
    def make_prior(self, y):
        param = self.fc_prior(y)
        prior = DiagonalGaussianDistribution(param)
        return prior
    
    def encode(self, x: torch.Tensor,y):
        # x: (B, 1, 128, 128)
        feat_map = self.encoder(x)  # (B, C_f, H_f, W_f)
        feat_flat = torch.flatten(feat_map, start_dim=1)
        inp = torch.cat([feat_flat, y], dim=1) 
        param = self.fc_encode(inp)
        posterior = DiagonalGaussianDistribution(param)
        return posterior


    # @staticmethod
    # def reparameterize(mu: torch.Tensor, logvar: torch.Tensor):
    #     """
    #     z = mu + sigma * eps, eps ~ N(0,I)
    #     """
    #     std = torch.exp(0.5 * logvar)
    #     eps = torch.randn_like(std)
    #     return mu + eps * std

    def decode(self, z: torch.Tensor,y) :
        inp = torch.cat([z, y], dim=1)
        h = self.fc_decode(inp)
        z_feat = h.view(h.size(0), -1, self.feat_h, self.feat_w)
        dec = self.decoder(z_feat)  # (B, C, 256, 256)
        return dec

    def forward(self, x: torch.Tensor,textlable,lpe,condi_struct):
        y=self.condiemb(textlable,lpe,condi_struct,train_mode=self.training)  # (B, hidden_size)
        posterior = self.encode(x,y)
        # 计算学习到的先验分布 P(z|y)
        prior = self.make_prior(y)
        z = posterior.sample()
        recon_x = self.decode(z,y)
        return recon_x, posterior, prior

    def training_step(self, batch, batch_idx):
        # 定义训练步骤、
        x = batch["image"]  # (B, 1, 128, 128)
        textlable = batch["labelid"]  # (B,)   
        lpe = batch["LPE"]  # (B, LPE_dim)
        condistruct=batch["cond_struct"]  #(B, struct_dim)  
        recon_x, posterior, prior = self.forward(x,textlable,lpe,condistruct)

        # 计算重建损失和KL散度损失

        recon_loss = F.l1_loss(recon_x, x, reduction='sum') / x.size(0)
        kl_loss = torch.mean(posterior.kl(other=prior))

        if self.current_epoch < self.mc.kl_warmup_epoch:
            current_weight = self.mc.kl_max * (self.current_epoch/ self.mc.kl_warmup_epoch)
        else:
            current_weight = self.mc.kl_max
        if self.current_epoch<75:
            genloss=0
        else:
            genx=self.generate(textlable, lpe,condistruct)
            genloss= F.l1_loss( genx,x, reduction='sum') / x.size(0)


        loss = recon_loss + current_weight * kl_loss +0.2*genloss
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('train/recon_loss', recon_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log('train/True_kl_loss', current_weight * kl_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log('train/gen_loss',genloss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return {"loss": loss, "batch": batch, "recon_x": recon_x}
    def on_train_batch_end(self, outputs,batch, batch_idx) :
        if int(self.global_step) % 2000 == 0:
            # 1. 获取数据
            recon_x = outputs["recon_x"]
            x = batch["image"]
            labelid = batch["labelid"]
            lpe = batch["LPE"]
            condi_struct=batch["cond_struct"]
            # 2. 执行生成测试 (Generation)
            # 这一步很重要，验证模型是否学会了根据条件凭空生成
            gen_x = self.generate(labelid, lpe,condi_struct)
            # 3. 准备绘图
            num_save = min(4, x.size(0)) # 保存前4张
            save_dir = os.path.join(self.logger.save_dir, "train_visualizations")
            os.makedirs(save_dir, exist_ok=True)
            
            x_np = x.detach().cpu().numpy()
            recon_np = recon_x.detach().cpu().numpy()
            gen_np = gen_x.detach().cpu().numpy()
            
            plt.figure(figsize=(10, 8)) # 调整画布大小
            for i in range(num_save):
                # 第一行：原始图片 (GT)
                plt.subplot(3, num_save, i + 1)
                plt.imshow(x_np[i, 0], cmap='gray')
                plt.title(f"GT {i}lable:{labelid[i].item()}")
                plt.axis('off')
                
                # 第二行：重建图片 (Recon)
                plt.subplot(3, num_save, num_save + i + 1)
                plt.imshow(recon_np[i, 0], cmap='gray')
                plt.title(f"Recon {i}")
                plt.axis('off')

                # 第三行：条件生成图片 (Gen)
                plt.subplot(3, num_save, 2 * num_save + i + 1)
                plt.imshow(gen_np[i, 0], cmap='gray')
                plt.title(f"Gen {i}")
                plt.axis('off')
                
            save_path = os.path.join(save_dir, f"step_{self.global_step}.png")
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close() # 务必关闭
    @torch.no_grad()
    def generate(self, labelid,lpe,condi_struct,tau=0.7):
        """
        根据给定的条件生成图像
        labelid: (B,)
        lpe: (B, LPE_dim)
        添加一个默认温度参数 tau，用于控制采样的多样性，默认为 1.0，低于 1.0 会使生成更集中，高于 1.0 会增加多样性。
        """
        was_training = self.training
        self.eval()  # 如果 decoder 有 BN/Dropout，这个很关键

        y = self.condiemb(labelid,lpe,condi_struct)  # (B, hidden_size)

        prior = self.make_prior(y)
        
        eps = torch.randn_like(prior.mean)
        z = prior.mean + tau * prior.std * eps
       
        gen = self.decode(z, y)

        if was_training:
            self.train()
        return gen
    
    @torch.no_grad()
    def filter_generate(self, labelid, lpe, condi_struct, tau=0.7, n=64,
                        w_kl=1.0, w_cycle=1.0,):
        """
        n次采样生成 -> 评分 -> 每个batch元素选最优

        评分由二部分组成（越小越好）：
        1) KL(q(z|x_hat,c) || p(z|c))         [w_kl]
        2) cycle: ||mu_q(x_hat,c) - z||^2     [w_cycle]

        """

        self.eval()

        # 条件向量
        y = self.condiemb(labelid, lpe, condi_struct)  # (B, hidden)
        prior = self.make_prior(y)                     # DiagonalGaussianDistribution

        B = y.size(0)

        # 保存最优
        best_score = torch.full((B,), float("inf"), device=y.device)
        best_gen = None

        for _ in range(n):
            # 采样 z ~ p(z|c)
            eps = torch.randn_like(prior.mean)
            z = prior.mean + tau * prior.std * eps    # (B, z_dim)

            x_prob = self.decode(z, y)                 # (B,1,H,W) or logits


            # 回编码得到 q(z|x_hat,c)
            post_hat = self.encode(x_prob, y)

            # 1) 每样本 KL（注意：DiagonalGaussianDistribution.kl 返回 (B,)）
            kl = post_hat.kl(other=prior)             # (B,)

            # 2) cycle consistency：mu_q(x_hat,c) 应接近采样的 z
            cycle = F.mse_loss(post_hat.mean, z, reduction="none").sum(dim=1)  # (B,)
            score = w_kl * kl + w_cycle * cycle            # (B,)
            # 更新每个batch元素的最优样本
            better = score < best_score
            best_score = torch.where(better, score, best_score)
            if best_gen is None:
                best_gen = x_prob
            else:
                best_gen = torch.where(better.view(B,1,1,1), x_prob, best_gen)

        return best_gen
    
    def cc_stats(self,mask: np.ndarray, connectivity: int = 2):
        """
        mask: (H,W) bool/0-1
        connectivity: 1=4连通, 2=8连通
        returns: num_cc, largest_ratio
        """
        struct = np.ones((3,3), dtype=np.int32) if connectivity == 2 else np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=np.int32)
        lab, num = cc_label(mask.astype(np.uint8), structure=struct)
        if num == 0:
            return 0, 0.0
        counts = np.bincount(lab.reshape(-1))
        counts[0] = 0
        total = counts.sum()
        largest = counts.max()
        return int(num), float(largest / (total + 1e-8))
    
    @torch.no_grad()
    def filter_generateV2(
        self,
        labelid, lpe, condi_struct,
        tau=0.9,
        n=64,                    # 外层：生成候选的次数（建议先 16~64）
        max_regen=20,            # 内层：每个候选中，每个样本最多重生成次数
        thr=0.5,                 # mask 阈值
        max_cc=1,                # 允许的连通域数量（1=强制单连通域）
        min_largest_ratio=0.9,  # 最大连通域占比阈值（允许小碎片）
        connectivity=2,          # 8连通
        w_kl=0.1,
        w_cycle=0.5,
        is_logits=False,         # 输出是 (B,1,128,128) 概率图就 False；若是 logits 则 True
    ):
        """
        完整流程：
        外层重复 n 次：
            - 内层对 batch 中每个样本：反复采 z -> decode -> 连通域检测
            直到合格或达到 max_regen（没合格就用最不碎的兜底）
            - 得到该轮候选的 x_final 和 z_final
            - 计算 score = w_kl*KL + w_cycle*cycle（逐样本）
            - 与历史 best_score 比较，逐样本更新 best_gen
        返回：best_gen (B,1,128,128)
        """

        self.eval()

        # ---- 1) 条件 & 先验 ----
        y = self.condiemb(labelid, lpe, condi_struct)  # (B, hidden)
        prior = self.make_prior(y)                      # prior.mean/std: (B, z_dim)

        B = y.size(0)
        device = y.device
        z_dim = prior.mean.size(1)

        # ---- 2) best 缓存（逐样本）----
        best_score = torch.full((B,), float("inf"), device=device)
        best_gen = torch.zeros((B, 1, 128, 128), device=device)  # 固定是 128x128
        best_z = torch.zeros((B, z_dim), device=device)
        # ---- 3) 外层：n 次候选 ----
        for _ in range(n):

            # 该轮候选最终输出（逐样本）
            x_final = torch.zeros((B, 1, 128, 128), device=device)
            z_final = torch.zeros((B, z_dim), device=device)
            ok = torch.zeros(B, dtype=torch.bool, device=device)
            regen_count = torch.zeros(B, dtype=torch.long, device=device)

            # 兜底：记录“最不碎”的那个（largest_ratio 最大）
            best_ratio_fb = torch.full((B,), -1.0, device=device)
            x_fb = torch.zeros((B, 1, 128, 128), device=device)
            z_fb = torch.zeros((B, z_dim), device=device)

            # ---- 4) 内层：只对未通过样本进行重生成 ----
            while True:
                active = (~ok) & (regen_count < max_regen)
                if not active.any():
                    break

                idx = torch.where(active)[0]           # 需要生成的样本索引
                bsz = idx.numel()

                # # 4.1 采样 z ~ p(z|c)（仅对 idx）
                eps = torch.randn((bsz, z_dim), device=device)
                z = prior.mean[idx] + tau * prior.std[idx] * eps     # (bsz, z_dim),实现可控的多样性的重参数化采样
                # z=prior.mode()[idx]  #直接用均值 不太行
                # 4.2 decode -> mask
                x_hat = self.decode(z, y[idx])         # (bsz,1,128,128)
                x_prob = torch.sigmoid(x_hat) if is_logits else x_hat

                # 4.3 连通域统计（逐样本）
                x_np = x_prob.detach().cpu().numpy()   # (bsz,1,128,128)
                ok_local = np.zeros((bsz,), dtype=np.bool_)
                ratio_local = np.zeros((bsz,), dtype=np.float32)

                for j in range(bsz):
                    mask2d = (x_np[j, 0] > thr)        # (128,128) bool 实现将灰度二值化
                    cc, lr = self.cc_stats(mask2d, connectivity=connectivity)  # (num_cc, largest_ratio)
                    ratio_local[j] = lr
                    ok_local[j] = (cc <= max_cc) and (lr >= min_largest_ratio)

                ok_local_t = torch.from_numpy(ok_local).to(device=device)
                ratio_local_t = torch.from_numpy(ratio_local).to(device=device)

                # 4.4 更新兜底（largest_ratio 最大者）
                better_fb = ratio_local_t > best_ratio_fb[idx]
                if better_fb.any():
                    take = idx[better_fb]
                    best_ratio_fb[take] = ratio_local_t[better_fb]
                    x_fb[take] = x_prob[better_fb]
                    z_fb[take] = z[better_fb]

                # 4.5 对通过者写入最终
                if ok_local_t.any():
                    good = idx[ok_local_t]
                    x_final[good] = x_prob[ok_local_t]
                    z_final[good] = z[ok_local_t]
                    ok[good] = True

                # 4.6 计数
                regen_count[idx] += 1

            # ---- 5) 内层结束：没通过的样本用兜底填充 ----
            if (~ok).any():
                bad = torch.where(~ok)[0]
                x_final[bad] = x_fb[bad]
                z_final[bad] = z_fb[bad]

            # ---- 6) 评分：KL + cycle（逐样本）----
            post_hat = self.encode(x_final, y)          # q(z|x_hat,c)

            kl = post_hat.kl(other=prior)               # (B,)
            cycle = F.mse_loss(post_hat.mean, z_final, reduction="none").sum(dim=1)  # (B,)

            score = w_kl * kl + w_cycle * cycle         # (B,)

            # ---- 7) 逐样本更新 best ----
            better = score < best_score                 # (B,)
            best_score = torch.where(better, score, best_score)
            best_gen = torch.where(better.view(B,1,1,1), x_final, best_gen)
            best_z = torch.where(better.view(B, 1), z_final, best_z)
        return best_gen, best_z
    def test_step(self, batch, batch_idx):
        x = batch["image"]  # (B, 1, 128, 128)
        textlable = batch["labelid"]  # (B,)   
        lpe = batch["LPE"]  # (B, LPE_dim)
        condi_struct=batch["cond_struct"]
        recon_x, posterior, prior = self.forward(x,textlable,lpe,condi_struct)
        # 计算重建损失和KL散度损失
        recon_loss = F.l1_loss(recon_x, x, reduction='sum') / x.size(0)
        kl_loss = torch.mean(posterior.kl(other=prior))

        self.kl_weight= self.kl_weight*self.mc.kl_Annealing if self.kl_weight<self.mc.kl_max else self.mc.kl_max # KL权重逐渐增加到0.1
        loss = recon_loss + self.kl_weight * kl_loss
        return loss
    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        # outputs 是 test_step 返回的字典
         
        test_gen_x,_ = self.filter_generateV2(batch["labelid"], batch["LPE"], batch["cond_struct"])
        x = batch["image"]
        
        # 仅保存每个 batch 的第一张图片，避免保存太多
        # 这里保存前 4 张对比
        num_save = min(4, x.size(0))
        
        # 创建保存目录
        save_dir = os.path.join(self.logger.save_dir, "test_visualizations")
        os.makedirs(save_dir, exist_ok=True)
        
        # 转换为 CPU numpy
        x_np = x.detach().cpu().numpy()
        gen_np = test_gen_x.detach().cpu().numpy()
        
        plt.figure(figsize=(5, 5))
        for i in range(num_save):
            # 原始图片
            plt.subplot(2, num_save, i + 1)
            plt.imshow(x_np[i, 0], cmap='gray')
            plt.title(f"Orig{i}lab:{batch['labelid'][i].item()}")
            plt.axis('off')
            
            # 生产图片
            plt.subplot(2, num_save, num_save + i + 1)
            plt.imshow(gen_np[i, 0], cmap='gray')
            plt.title(f"gen {i}")
            plt.axis('off')
            
        save_path = os.path.join(save_dir, f"batch_{batch_idx}.png")
        plt.tight_layout()
        plt.savefig(save_path)
        # plt.imsave(save_path,recon_np[0,0], cmap='gray') #原样保存128*128
        plt.close() # 关闭图像释放内存
        return super().on_test_batch_end(outputs, batch, batch_idx, dataloader_idx)
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=100,eta_min=1e-6)
        return [optimizer]


