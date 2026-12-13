"""3D-conv temporal VAE: the *render latent* of the spec (component B).

One 16-frame chunk (B,3,16,64,64) <-> latent (B,C,4,16,16). Chunks are encoded
and decoded independently, so a chunk's latent never depends on other chunks;
that keeps chunk-autoregressive modelling clean and makes chunk seams something
we can measure (see eval/gate_m1.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import VAEConfig


def _conv(cin, cout, stride=1):
    # replicate padding avoids dark borders/seams at the chunk's temporal edges
    return nn.Conv3d(cin, cout, 3, stride=stride, padding=1, padding_mode="replicate")


class ResBlock(nn.Module):
    def __init__(self, c: int, groups: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(groups, c), _conv(c, c)
        self.n2, self.c2 = nn.GroupNorm(groups, c), _conv(c, c)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return x + h


class Up(nn.Module):
    """Nearest-neighbour x2 (time, height, width) then conv: avoids checkerboard artefacts."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv = _conv(cin, cout)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class VideoVAE(nn.Module):
    def __init__(self, cfg: VAEConfig = VAEConfig()):
        super().__init__()
        self.cfg = cfg
        s, (c1, c2), L, g = cfg.stem_channels, cfg.channels, cfg.latent_channels, cfg.groups
        self.enc = nn.Sequential(
            _conv(cfg.in_channels, s),
            nn.SiLU(),
            _conv(s, c1, stride=2),  # 16x64x64 -> 8x32x32
            ResBlock(c1, g),
            _conv(c1, c2, stride=2),  # -> 4x16x16
            ResBlock(c2, g),
            ResBlock(c2, g),
            nn.GroupNorm(g, c2),
            nn.SiLU(),
            _conv(c2, 2 * L),  # mean and log-variance
        )
        self.dec_in = _conv(L, c2)
        self.dec = nn.Sequential(
            ResBlock(c2, g),
            ResBlock(c2, g),
            Up(c2, c1),  # -> 8x32x32
            ResBlock(c1, g),
            Up(c1, s),  # -> 16x64x64
            nn.GroupNorm(g, s),
            nn.SiLU(),
            _conv(s, cfg.in_channels),
        )

    # x: (B,3,T,H,W) in [0,1]
    def encode(self, x):
        mean, logvar = self.enc(x * 2 - 1).chunk(2, dim=1)
        return mean, logvar.clamp(-20.0, 10.0)

    def decode(self, z):
        return (self.dec(self.dec_in(z)) + 1) / 2  # [0,1]-ish; not clamped (loss sees raw output)

    def forward(self, x, sample: bool = True):
        mean, logvar = self.encode(x)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean
        return self.decode(z), mean, logvar

    # ---- multi-chunk helpers: every chunk is processed independently
    @torch.no_grad()
    def encode_video(self, video: torch.Tensor, chunk_frames: int = 16) -> torch.Tensor:
        """video (B,3,T,H,W) in [0,1], T multiple of chunk_frames -> latent means (B,n,C,t,h,w)."""
        B, C, T, H, W = video.shape
        n = T // chunk_frames
        chunks = video.reshape(B, C, n, chunk_frames, H, W).permute(0, 2, 1, 3, 4, 5).reshape(B * n, C, chunk_frames, H, W)
        mean, _ = self.encode(chunks)
        return mean.reshape(B, n, *mean.shape[1:])

    @torch.no_grad()
    def decode_video(self, z: torch.Tensor) -> torch.Tensor:
        """latent (B,n,C,t,h,w) -> video (B,3,n*T,H,W), clamped to [0,1]."""
        B, n = z.shape[:2]
        out = self.decode(z.reshape(B * n, *z.shape[2:])).clamp(0, 1)
        _, C, T, H, W = out.shape
        return out.reshape(B, n, C, T, H, W).permute(0, 2, 1, 3, 4, 5).reshape(B, C, n * T, H, W)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def video_to_tensor(video, device=None) -> torch.Tensor:
    """(B,T,H,W,3) uint8 numpy/tensor -> (B,3,T,H,W) float in [0,1]."""
    t = torch.as_tensor(video)
    t = t.permute(0, 4, 1, 2, 3).float() / 255.0 if t.dtype == torch.uint8 else t.permute(0, 4, 1, 2, 3).float()
    return t if device is None else t.to(device)


def tensor_to_video(t: torch.Tensor):
    """(B,3,T,H,W) float in [0,1] -> (B,T,H,W,3) uint8 numpy."""
    return (t.clamp(0, 1).permute(0, 2, 3, 4, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
