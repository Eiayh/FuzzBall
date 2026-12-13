"""Text-conditioned latent generator for one chunk (spec component E, M2 version).

A DiT (adaLN-Zero) over patchified render-latent tokens, with cross-attention to text tokens,
trained with rectified flow / flow matching:

    x_t = (1 - t) * noise + t * data,   target velocity v = data - noise,   t in [0, 1].

Sampling integrates dx/dt = v(x, t) with Euler from t=0 (noise) to t=1 (data).
Classifier-free guidance uses the empty caption as the unconditional input.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GeneratorConfig
from .text import TextEncoder


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t in [0,1] (B,) -> sinusoidal (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, x, ctx=None, key_pad=None):
        ctx = x if ctx is None else ctx
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        mask = None if key_pad is None else (~key_pad)[:, None, None, :]  # True = attend
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        self.nc = nn.LayerNorm(dim)
        self.cross = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c, text, text_pad):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        x = x + g1[:, None] * self.attn(modulate(self.n1(x), s1, sc1))
        x = x + self.cross(self.nc(x), text, text_pad)
        return x + g2[:, None] * self.mlp(modulate(self.n2(x), s2, sc2))


class ChunkGenerator(nn.Module):
    """forward(x_t, t, text_ids) -> predicted velocity, same shape as x_t (B,C,t,h,w)."""

    def __init__(self, cfg: GeneratorConfig):
        super().__init__()
        assert cfg.vocab_size > 0, "set GeneratorConfig.vocab_size (len(Vocab()))"
        self.cfg = cfg
        C, T, H, W = cfg.latent_shape
        pt, ph, pw = cfg.patch
        assert T % pt == 0 and H % ph == 0 and W % pw == 0
        self.grid = (T // pt, H // ph, W // pw)
        D = cfg.dim
        self.text = TextEncoder(cfg.vocab_size, D, cfg.heads, cfg.text_layers, cfg.text_max_len)
        self.patch = nn.Conv3d(C, D, cfg.patch, stride=cfg.patch)
        gt, gh, gw = self.grid
        self.pos_t, self.pos_h, self.pos_w = (nn.Parameter(torch.randn(1, n, D) * 0.02) for n in (gt, gh, gw))
        self.t_mlp = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList(Block(D, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.nf = nn.LayerNorm(D, elementwise_affine=False)
        self.ada_f = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.proj = nn.Linear(D, C * pt * ph * pw)
        for m in (self.ada_f[1], self.proj):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _pos(self):
        gt, gh, gw = self.grid
        p = self.pos_t[:, :, None, None] + self.pos_h[:, None, :, None] + self.pos_w[:, None, None, :]
        return p.reshape(1, gt * gh * gw, -1)

    def forward(self, x, t, text_ids):
        B = x.shape[0]
        text, pad = self.text(text_ids)
        h = self.patch(x).flatten(2).transpose(1, 2) + self._pos()  # (B,N,D)
        c = self.t_mlp(timestep_embedding(t, self.cfg.dim))
        for blk in self.blocks:
            h = blk(h, c, text, pad)
        shift, scale = self.ada_f(c).chunk(2, dim=-1)
        out = self.proj(modulate(self.nf(h), shift, scale))  # (B,N,C*pt*ph*pw)
        C = self.cfg.latent_shape[0]
        pt, ph, pw = self.cfg.patch
        gt, gh, gw = self.grid
        out = out.view(B, gt, gh, gw, C, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return out.reshape(B, C, gt * pt, gh * ph, gw * pw)


# ----------------------------------------------------------------------------- flow matching


def sample_t(B: int, device, logit_std: float = 1.0, generator=None) -> torch.Tensor:
    n = torch.randn(B, device=device, generator=generator)
    return torch.sigmoid(n * logit_std) if logit_std > 0 else torch.rand(B, device=device, generator=generator)


def flow_matching_loss(model, x1, text_ids, *, null_ids=None, p_uncond=0.0, t_logit_std=1.0):
    """x1: clean (normalised) latents. Returns (loss, parts)."""
    B = x1.shape[0]
    t = sample_t(B, x1.device, t_logit_std)
    x0 = torch.randn_like(x1)
    xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * x1
    if p_uncond > 0 and null_ids is not None:
        drop = torch.rand(B, device=x1.device) < p_uncond
        text_ids = torch.where(drop[:, None], null_ids.expand(B, -1), text_ids)
    v = model(xt, t, text_ids)
    loss = F.mse_loss(v.float(), (x1 - x0).float())
    return loss, {"fm_loss": loss.item()}


@torch.no_grad()
def sample_euler(model, text_ids, *, steps=20, cfg_scale=1.0, null_ids=None, generator=None, latent_shape=None):
    """Integrate noise -> data. text_ids (B,L). Returns normalised latents (B,*latent_shape)."""
    B, dev = text_ids.shape[0], text_ids.device
    shape = tuple(latent_shape or model.cfg.latent_shape)
    x = torch.randn(B, *shape, device=dev, generator=generator)
    ts = torch.linspace(0, 1, steps + 1, device=dev)
    use_cfg = cfg_scale != 1.0
    if use_cfg:
        assert null_ids is not None
        both = torch.cat([text_ids, null_ids.expand(B, -1)])
    for i in range(steps):
        t = ts[i].expand(B)
        if use_cfg:
            vc, vu = model(torch.cat([x, x]), torch.cat([t, t]), both).chunk(2)
            v = vu + cfg_scale * (vc - vu)
        else:
            v = model(x, t, text_ids)
        x = x + (ts[i + 1] - ts[i]) * v
    return x
