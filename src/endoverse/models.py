import math

import torch
from torch import nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    """Small latent transformer block for global context modeling."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.03):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ResidualConvBlock(nn.Module):
    """Residual convolution block with GroupNorm for small batch stability."""

    def __init__(self, channels):
        super().__init__()
        groups = max(1, min(8, channels // 8))
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class UpBlock(nn.Module):
    """Checkerboard-free upsampling block.

    Nearest-neighbor upsampling followed by convolution avoids the visible
    checkerboard artifacts produced by transposed convolutions on some runs.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.SiLU(),
            ResidualConvBlock(out_channels),
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class SharedLatentWorldModel(nn.Module):
    """2.5D sequence-conditioned pelvic MRI synthesis model.

    Input is a small stack of neighboring source-sequence slices. Output is
    a generated target-sequence center slice.
    """

    def __init__(self, in_channels=3, hidden_channels=40, latent_dim=160, depth=3, num_heads=4, num_modalities=4):
        super().__init__()
        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            ResidualConvBlock(hidden_channels),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels * 2, 4, 2, 1),
            nn.SiLU(),
            ResidualConvBlock(hidden_channels * 2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, latent_dim, 4, 2, 1),
            nn.SiLU(),
            ResidualConvBlock(latent_dim),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, 4, 2, 1),
            nn.SiLU(),
            ResidualConvBlock(latent_dim),
        )

        self.modality = nn.Embedding(num_modalities, latent_dim)
        self.blocks = nn.ModuleList([TransformerBlock(latent_dim, num_heads) for _ in range(depth)])
        self._pos_cache = None

        self.up1 = UpBlock(latent_dim, latent_dim)
        self.up2 = UpBlock(latent_dim + latent_dim, hidden_channels * 2)
        self.up3 = UpBlock(hidden_channels * 4, hidden_channels)
        self.final = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 1, 1),
            nn.Sigmoid(),
        )

    def _positional_encoding(self, length, dim, device):
        pos = torch.arange(length, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
        pe = torch.zeros(1, length, dim, device=device)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def _bottleneck(self, z, modality_id):
        b, c, h, w = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        if self._pos_cache is None or self._pos_cache.shape[1] != tokens.shape[1] or self._pos_cache.shape[2] != tokens.shape[2]:
            self._pos_cache = self._positional_encoding(tokens.shape[1], tokens.shape[2], tokens.device)
        tokens = tokens + self._pos_cache + self.modality(modality_id).unsqueeze(1)
        for block in self.blocks:
            tokens = block(tokens)
        pooled = tokens.mean(1)
        return tokens.transpose(1, 2).reshape(b, c, h, w), pooled

    def encode(self, x, modality_id):
        s1 = self.encoder1(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        z = self.down3(s3)
        z, pooled = self._bottleneck(z, modality_id)
        return z, pooled, (s1, s2, s3)

    def decode(self, z, skips, target_id):
        s1, s2, s3 = skips
        z = z + self.modality(target_id).unsqueeze(-1).unsqueeze(-1)
        x = self.up1(z)
        x = self.up2(torch.cat([x, s3], dim=1))
        x = self.up3(torch.cat([x, s2], dim=1))
        return self.final(torch.cat([x, s1], dim=1))

    def forward(self, source, source_id, target_id):
        z, pooled, skips = self.encode(source, source_id)
        reconstruction = self.decode(z, skips, source_id)
        translation = self.decode(z, skips, target_id)

        # Cycle consistency uses the generated target image repeated as local context.
        cycle_in = translation.repeat(1, source.shape[1], 1, 1)
        z2, _, skips2 = self.encode(cycle_in, target_id)
        cycle = self.decode(z2, skips2, source_id)
        return {
            "reconstruction": reconstruction,
            "translation": translation,
            "cycle": cycle,
            "latent_pooled": pooled,
        }
