import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class FFTAttention(nn.Module):
    def __init__(self, dim: int, patch_size: int):
        super(FFTAttention, self).__init__()
        self.patch_size = patch_size

        # 通道变换层
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=7, padding=7 // 2, groups=dim * 2)

        self.norm = LayerNorm(dim, "WithBias")
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1)

    def pad_and_rearrange(self, x):
        b, c, h, w = x.shape
        # 计算填充量
        pad_h = (self.patch_size - (h % self.patch_size)) % self.patch_size
        pad_w = (self.patch_size - (w % self.patch_size)) % self.patch_size
        x = F.pad(x, (0, pad_w, 0, pad_h), value=0)
        # 重排列为分块形式: (B, C, H, W) -> (B, C, H_p, W_p, p1, p2)
        x = rearrange(x, 'b c (h p1) (w p2) -> b c h w p1 p2',
                      p1=self.patch_size, p2=self.patch_size)
        return x

    def rearrange_to_original(self, x, original_shape):
        h_orig, w_orig = original_shape
        # 重排列回原始图像: (B, C, H_p, W_p, p1, p2) -> (B, C, H, W)
        x = rearrange(x, 'b c h w p1 p2 -> b c (h p1) (w p2)')
        x = x[:, :, :h_orig, :w_orig]  # 移除填充部分
        return x

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 生成Q、K、V
        q = self.q_dwconv(self.q(x))  # (B, C, H, W)
        kv = self.kv_dwconv(self.kv(x))  # (B, 2C, H, W)
        k, v = torch.chunk(kv, 2, dim=1)  # 各(B, C, H, W)

        # 2. 分块处理
        q_patches = self.pad_and_rearrange(q)  # (B, C, H_p, W_p, p1, p2)
        k_patches = self.pad_and_rearrange(k)

        # 3. 频域相乘
        q_fft = torch.fft.rfft2(q_patches.float())  # 转换为复数
        k_fft = torch.fft.rfft2(k_patches.float())
        out_fft = q_fft * k_fft  # 复数逐元素乘
        out = torch.fft.irfft2(out_fft, s=(self.patch_size, self.patch_size))  # 逆变换

        # 4. 恢复原始尺寸
        out = self.rearrange_to_original(out, (H, W))
        out = self.norm(out)

        # 5. 与V相乘并投影输出
        out = out * v  # 空间注意力加权
        out = self.proj_out(out)
        return out


class FFTTransformerBlock(nn.Module):
    def __init__(self, dim: int, patch_size: int, mlp_ratio=2.0):
        super(FFTTransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, "WithBias")
        self.attn = FFTAttention(dim, patch_size)

        self.norm2 = LayerNorm(dim, "WithBias")
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1)
        )

    def forward(self, x):
        # Residual 1: Attention Block
        x_res1 = x
        x = self.norm1(x)
        x = self.attn(x)
        x = x + x_res1

        # Residual 2: MLP Block
        x_res2 = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + x_res2

        return x

class RDB_Block(nn.Module):
    def __init__(self, nf=32, gc=16, patch_size=8, mlp_ratio=2.0):
        super().__init__()
        self.rdb = ResidualDense(nf, gc)
        self.fft_block = FFTTransformerBlock(nf, patch_size, mlp_ratio)
        self.fusion_mlp = nn.Sequential(
            nn.Conv2d(nf * 2, nf, 1),
            nn.ReLU(),
            nn.Conv2d(nf, 1, 1),  # 输出融合权重
            nn.Sigmoid()
        )

    def forward(self, x):
        rdb_out = self.rdb(x)
        fft_out = self.fft_block(x)
        x = torch.cat([rdb_out, fft_out], dim=1)
        weight = self.fusion_mlp(x)
        return rdb_out * weight + fft_out * (1 - weight)


