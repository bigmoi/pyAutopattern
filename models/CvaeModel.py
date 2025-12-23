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
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = torch.nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings
    

class StructCondEncoder(nn.Module):
    def __init__(self,LPE_dim: int, num_types: int, hop_k: int, hidden: int):
        super().__init__()
        self.num_types = num_types
        self.hop_k = hop_k
        #orangenal condition embedder
        self.label_embedder = LabelEmbedder(num_types+1, hidden, 0.0)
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

    def forward(self, lable,LPE,cond_struct: torch.Tensor, use_graph=True):
        """
        cond_struct: (N, 1+1+K+4*num_types)  #61 维结构
        """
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
        lab_emb=self.label_embedder(lable, False)  # (B, hidden_size)
        lpe_emb = self.LPE_embedder(LPE)  # (B, hidden_size)
        a = self.enc_a(deg_self_hop)
        b = self.enc_b(nei_hist)
        c = self.enc_c(dist_rbf)

        if use_graph:
            d = self.enc_d(torch.cat([type_mask, type_counts], dim=1))
        else:
            d = torch.zeros_like(a)

        out = self.fuser(torch.cat([ lab_emb,lpe_emb,a, b, c, d], dim=1))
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
            hidden=model_config["hidden_size"]
        )

         # [新增] 计算先验分布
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
        y=self.condiemb(textlable,lpe,condi_struct)  # (B, hidden_size)
        posterior = self.encode(x,y)
        # [修改] 计算学习到的先验分布 P(z|y)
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

        current_weight = self.mc.kl_max
        if self.current_epoch < self.mc.kl_warmup_epoch:
            current_weight = self.mc.kl_max * (self.current_epoch/ self.mc.kl_warmup_epoch)
        else:
            current_weight = self.mc.kl_max

        loss = recon_loss + current_weight * kl_loss
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('train/recon_loss', recon_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log('train/True_kl_loss', current_weight * kl_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return {"loss": loss, "batch": batch, "recon_x": recon_x}
    def on_train_batch_end(self, outputs,batch, batch_idx) :
        if int(self.global_step) % 2000 == 0:
            # 1. 获取数据
            recon_x = outputs["recon_x"]
            x = batch["image"]
            labelid = batch["labelid"]
            lpe = batch["LPE"]
            
            # 2. 执行生成测试 (Generation)
            # 这一步很重要，验证模型是否学会了根据条件凭空生成
            gen_x = self.generate(labelid, lpe)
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
    
    def test_step(self, batch, batch_idx):
        x = batch["image"]  # (B, 1, 128, 128)
        textlable = batch["labelid"]  # (B,)   
        lpe = batch["LPE"]  # (B, LPE_dim)
        recon_x, posterior, prior = self.forward(x,textlable,lpe)
        # 计算重建损失和KL散度损失
        recon_loss = F.l1_loss(recon_x, x, reduction='sum') / x.size(0)
        kl_loss = torch.mean(posterior.kl(other=prior))

        self.kl_weight= self.kl_weight*self.mc.kl_Annealing if self.kl_weight<self.mc.kl_max else self.mc.kl_max # KL权重逐渐增加到0.1
        loss = recon_loss + self.kl_weight * kl_loss



        return loss
    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        # outputs 是 test_step 返回的字典
         
        test_recon_x = self.generate(batch["labelid"], batch["LPE"])
        x = batch["image"]
        
        # 仅保存每个 batch 的第一张图片，避免保存太多
        # 或者你可以保存整个 batch，这里演示保存前 4 张对比
        num_save = min(6, x.size(0))
        
        # 创建保存目录
        save_dir = os.path.join(self.logger.save_dir, "test_visualizations")
        os.makedirs(save_dir, exist_ok=True)
        
        # 转换为 CPU numpy
        x_np = x.detach().cpu().numpy()
        recon_np = test_recon_x.detach().cpu().numpy()
        
        plt.figure(figsize=(10, 5))
        for i in range(num_save):
            # 原始图片
            plt.subplot(2, num_save, i + 1)
            plt.imshow(x_np[i, 0], cmap='gray')
            plt.title(f"Original{i}lable:{batch['labelid'][i].item()}")
            plt.axis('off')
            
            # 重建图片
            plt.subplot(2, num_save, num_save + i + 1)
            plt.imshow(recon_np[i, 0], cmap='gray')
            plt.title(f"Recon {i}")
            plt.axis('off')
            
        save_path = os.path.join(save_dir, f"batch_{batch_idx}.png")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close() # 关闭图像释放内存
        return super().on_test_batch_end(outputs, batch, batch_idx, dataloader_idx)
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=100,eta_min=1e-6)
        return [optimizer]


