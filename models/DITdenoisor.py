import torch
import torch.nn as nn
import math
import numpy as np
# 
from timm.layers.patch_embed import PatchEmbed
from timm.layers.mlp import Mlp
from timm.layers.attention import Attention

import torch.nn as nn
# ======================= 1. 基础组件 (保持不变) ======================= #

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size), 
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

# ======================= 2. 修改后的组件 (适配 2D 图像) ======================= #

class FinalLayer(nn.Module):
    """
    修改后的输出层：将 hidden_size 投影回 Patch 的像素空间
    输出维度: patch_size * patch_size * out_channels
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # 这里的输出维度是 patch 的像素总数
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

# 2D 位置编码 (直接复用你提供的逻辑，做成工具函数调用)
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w, h
    grid = np.stack(grid, axis=0)       # (2, H, W)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    return pos_embed

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb

# ======================= 3. 主模型 (DiT for Image) ======================= #

class DiTImageDenoisor(nn.Module):
    def __init__(
        self,
        input_size=128,    # 图像大小
        patch_size=8,      # Patch 大小 (越小细节越好，但计算量越大。128图推荐 4 或 8)
        in_channels=1,     # 输入通道数 (二值图为1，RGB为3)
        hidden_size=384,   # 推荐 DiT-Small 级别配置
        depth=12,          # 深度
        num_heads=6,       # 头数
        mlp_ratio=4.0,
        learn_sigma=False, # 简单起见，不学习方差，只预测噪
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.input_size = input_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # 1. Image Patch Embedding (替代原来的 inlinear)
        # 将 (B, C, H, W) -> (B, N, D)
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        num_patches = self.x_embedder.num_patches
        
        # 2. Time Embedder
        self.t_embedder = TimestepEmbedder(hidden_size)
        
   
        
        # 4. Positional Embedding (使用 2D SinCos)
        # grid_size = 128 // 8 = 16
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        
        # 5. Transformer Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])

        # 6. Final Layer (Unpatchify Projection)
        self.outlinear = FinalLayer(hidden_size, patch_size, self.out_channels)
        
        self.initialize_weights()

    def initialize_weights(self):
        # 初始化 PatchEmbed 和 Linear
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # 初始化 Pos Embed (2D)
        # grid_size = int(self.input_size / self.patch_size)
        grid_size = int(self.x_embedder.num_patches ** 0.5)
        pos_embed = get_2d_sincos_pos_embed(self.hidden_size, grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # 初始化特殊层
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        
        # 零初始化 DiT Block 的 AdaLN 最后一层 (使其初始表现为 Identity)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        
        # 零初始化 Final Layer (使其初始预测为 0)
        nn.init.constant_(self.outlinear.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.outlinear.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.outlinear.linear.weight, 0)
        nn.init.constant_(self.outlinear.linear.bias, 0)

    def unpatchify(self, x):
        """
        将 (B,patch_size*patch_size*C) 还原为 (B, C, H, W)
        """
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t,condition):
        """
        x: [B, C, H, W]  (对于二值图 C=1)
        t: [B]
        textlable: [B, label_dim]
        lpe: [B, LPE_dim]
        condi_struct: [B, struct_dim]
        """
        
        # 1. Patchify: (B, C, H, W) -> (B, N, D)
        x = self.x_embedder(x)
        x = x + self.pos_embed

        # 2. Conditions
        t_emb = self.t_embedder(t)                             # [B, D]
        y_emb = condition # [B, D]
        c = t_emb + y_emb                                      # 融合时间与条件

        # 3. Transformer Blocks
        for block in self.blocks:
            x = block(x, c)
            
        # 4. Final Projection: (B, N, D) -> (B, N, P*P*C)
        x = self.outlinear(x, c)
        
        # 5. Unpatchify: (B, N, P*P*C) -> (B, C, H, W)
        out_img = self.unpatchify(x)
        
        return out_img


if __name__ == "__main__":
    # 配置
    img_size = 128
    patch_size = 8  # 128/8 = 16x16 grid = 256 tokens
    hidden_size = 384
    
    # 输入模拟
    B = 4
    x = torch.randn(B, 1, img_size, img_size)  # 输入图像 (B, 1, 128, 128)
    t = torch.randint(0, 1000, (B,))
    
    # 你的 Conditionenbad 输入
    # 注意：panelcondition 的维度必须等于 hidden_size，或者你需要加一个 Linear 投影层
    # 这里假设输入维度已经是 hidden_size
    textlable = torch.randint(0, 14, (B,), dtype=torch.long)  # 模拟文本标签嵌入
    lpe = torch.randn(B, 8)                  # 模拟 LPE 向
    condi_struct = torch.randn(B, 61)        # 模拟结构条件向量
    
    model = DiTImageDenoisor(
        input_size=img_size, 
        patch_size=patch_size, 
        in_channels=1, 
        hidden_size=hidden_size, 
        depth=4, 
        num_heads=6
    )
    
    out = model(x, t, textlable, lpe, condi_struct)
    print(f"\n输入图像: {x.shape}")
    print(f"最终输出: {out.shape}") # 应该也是 (B, 1, 128, 128)