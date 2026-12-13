"""Reconstruction metrics for the decoder gate. Videos are (B,3,T,H,W) float in [0,1]."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-clip PSNR in dB (peak = 1). With a (B,1,T,H,W) mask, only masked pixels count."""
    se = (recon.clamp(0, 1) - target) ** 2
    if mask is None:
        mse = se.flatten(1).mean(1)
    else:
        m = mask.expand_as(se)
        mse = (se * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-10))


def foreground_mask(target: torch.Tensor, thresh: float = 0.35, dilate: int = 3) -> torch.Tensor:
    """Pixels near objects: GT foreground dilated by `dilate` px. Backgrounds dominate plain PSNR, so
    this isolates the part of the image that carries the objects."""
    B, C, T, H, W = target.shape
    fg = (target.amax(dim=1) > thresh).float().reshape(B * T, 1, H, W)
    fg = F.max_pool2d(fg, 2 * dilate + 1, stride=1, padding=dilate)
    return fg.reshape(B, T, 1, H, W).permute(0, 2, 1, 3, 4)


def _gauss(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-clip mean SSIM (gaussian 11x11, per frame and channel, data range 1)."""
    B, C, T, H, W = target.shape
    a = recon.clamp(0, 1).permute(0, 2, 1, 3, 4).reshape(B * T * C, 1, H, W)
    b = target.permute(0, 2, 1, 3, 4).reshape(B * T * C, 1, H, W)
    k = _gauss(device=a.device)
    f = lambda x: F.conv2d(x, k)  # noqa: E731  ('valid' windows)
    mu_a, mu_b = f(a), f(b)
    saa, sbb, sab = f(a * a) - mu_a**2, f(b * b) - mu_b**2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (saa + sbb + c2))
    return s.reshape(B, -1).mean(1)


def seam_ratio(recon: torch.Tensor, target: torch.Tensor, chunk_frames: int = 16) -> float:
    """Do independently decoded chunks show visible seams?

    Compares the error of the frame-to-frame *change* at chunk boundaries with the same error
    inside chunks. ~1 means no seam; clearly above 1 means the boundary is worse than the interior.
    """
    T = target.shape[2]
    if T <= chunk_frames:
        return float("nan")
    d_err = ((recon.clamp(0, 1)[:, :, 1:] - recon.clamp(0, 1)[:, :, :-1]) - (target[:, :, 1:] - target[:, :, :-1])).abs()
    d_err = d_err.mean(dim=(0, 1, 3, 4))  # (T-1,) error of the step t -> t+1
    boundary = torch.zeros(T - 1, dtype=torch.bool)
    boundary[chunk_frames - 1 :: chunk_frames] = True
    boundary = boundary[: T - 1]
    return float(d_err[boundary].mean() / d_err[~boundary].mean().clamp(min=1e-8))
