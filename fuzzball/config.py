"""Configuration dataclasses. One per component; M0 only needs DataConfig.

Values are starting choices, not claimed optima (see docs/SPEC.md).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    """FuzzShapes: procedural captioned shape videos."""

    height: int = 64
    width: int = 64
    fps: int = 8
    chunk_frames: int = 16  # frames per chunk (2 s at 8 fps)

    radius: float = 6.0  # shape half-extent in px
    margin: float = 1.0  # extra px between shape edge and canvas edge
    min_gap: float = 3.0  # min px gap between object bounding boxes, at all times

    # px / frame for the three speed classes ("normal" is never named in a caption)
    speeds: tuple[tuple[str, float], ...] = (("slow", 0.75), ("normal", 1.5), ("fast", 2.25))

    p_two_objects: float = 0.4
    p_still: float = 0.2  # per object per chunk
    p_recolor: float = 0.3  # per object per chunk (chunks >= 1)
    p_color_unstated: float = 0.3  # initial colour omitted from caption (multimodal case)
    p_speed_stated: float = 0.5  # otherwise speed is sampled and not mentioned

    def speed_px(self, name: str) -> float:
        return dict(self.speeds)[name]

    @property
    def center_lo(self) -> tuple[float, float]:
        m = self.radius + self.margin
        return (m, m)

    @property
    def center_hi(self) -> tuple[float, float]:
        m = self.radius + self.margin
        return (self.width - m, self.height - m)


@dataclass(frozen=True)
class VAEConfig:
    """3D-conv temporal VAE: one chunk (16x64x64) -> latent (C, 4, 16, 16)."""

    in_channels: int = 3
    stem_channels: int = 24  # full-resolution stem/head width (kept thin: it runs at 16x64x64)
    channels: tuple[int, int] = (64, 96)  # widths after each stride-2 stage
    latent_channels: int = 8
    groups: int = 8  # GroupNorm groups
    # compression is fixed by the two stride-2 stages: x4 temporal, x4 spatial


@dataclass(frozen=True)
class VAETrainConfig:
    steps: int = 6000
    batch_size: int = 16  # clips of n_chunks chunks; each chunk is an independent sample
    n_chunks: int = 2
    lr: float = 5e-4
    min_lr_frac: float = 0.05
    warmup: int = 200
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # loss = fg_weighted_L1 + mse_weight * MSE + kl_weight * KL
    mse_weight: float = 1.0
    kl_weight: float = 1e-5
    fg_weight: float = 4.0  # extra L1 weight on foreground pixels (objects are ~3% of pixels)
    seed: int = 0
    log_every: int = 50
    eval_every: int = 500
    ckpt_every: int = 500
    num_workers: int = 2


@dataclass(frozen=True)
class GeneratorConfig:
    """Text-conditioned DiT over one chunk's render latent (M2). Latent shape comes from the VAE."""

    latent_shape: tuple[int, int, int, int] = (8, 4, 16, 16)  # (C, t, h, w) from VAEConfig
    patch: tuple[int, int, int] = (1, 2, 2)  # -> 4*8*8 = 256 tokens
    dim: int = 256
    depth: int = 8
    heads: int = 4
    mlp_ratio: float = 4.0
    text_layers: int = 2
    text_max_len: int = 128
    vocab_size: int = 0  # set from Vocab at construction time


@dataclass(frozen=True)
class GenTrainConfig:
    steps: int = 20000
    batch_size: int = 64
    n_chunks: int = 1  # M2 trains on single-chunk clips
    lr: float = 3e-4
    min_lr_frac: float = 0.05
    warmup: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    p_uncond: float = 0.1  # caption dropout, enables classifier-free guidance
    t_logit_std: float = 1.0  # flow time ~ sigmoid(N(0, std)); 0 => uniform
    seed: int = 0
    log_every: int = 50
    eval_every: int = 1000
    ckpt_every: int = 1000
    num_workers: int = 2
