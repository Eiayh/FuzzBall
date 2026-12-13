"""Train the video autoencoder (M1).

    python -m fuzzball.train.train_vae --out runs/vae

Resumable: re-running with the same --out continues from <out>/vae_last.pt.
Every loss term is logged separately to <out>/log.jsonl.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ..config import DataConfig, VAEConfig, VAETrainConfig
from ..data.fuzzshapes import make_clip
from ..eval.recon_metrics import foreground_mask, psnr
from ..models.vae import VideoVAE, n_params, video_to_tensor
from ..utils import JsonlLogger, load_checkpoint, save_checkpoint, seed_everything


class VideoOnly(Dataset):
    """Fresh procedural clips; index i is always the same clip (so resuming is exact)."""

    def __init__(self, split: str, length: int, n_chunks: int, seed: int, cfg: DataConfig = DataConfig()):
        self.split, self.length, self.n_chunks, self.seed, self.cfg = split, length, n_chunks, seed, cfg

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return make_clip(self.split, i, self.n_chunks, self.cfg, self.seed).video


def to_chunks(video_bt: torch.Tensor, chunk_frames: int) -> torch.Tensor:
    """(B,3,n*F,H,W) -> (B*n,3,F,H,W): each chunk becomes an independent sample."""
    B, C, T, H, W = video_bt.shape
    n = T // chunk_frames
    return video_bt.reshape(B, C, n, chunk_frames, H, W).permute(0, 2, 1, 3, 4, 5).reshape(B * n, C, chunk_frames, H, W)


def vae_loss(x, recon, mean, logvar, tc: VAETrainConfig, fg_thresh: float = 0.35):
    fg = (x.amax(dim=1, keepdim=True) > fg_thresh).float()
    l1 = ((1 + tc.fg_weight * fg) * (recon - x).abs()).mean()
    mse = F.mse_loss(recon, x)
    kl = (-0.5 * (1 + logvar - mean**2 - logvar.exp())).mean()
    total = l1 + tc.mse_weight * mse + tc.kl_weight * kl
    return total, {"l1_fg": l1.item(), "mse": mse.item(), "kl": kl.item(), "total": total.item()}


def lr_at(step: int, tc: VAETrainConfig) -> float:
    if step < tc.warmup:
        return tc.lr * (step + 1) / tc.warmup
    p = (step - tc.warmup) / max(1, tc.steps - tc.warmup)
    return tc.lr * (tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


@torch.no_grad()
def quick_eval(model, val_videos: np.ndarray, device, chunk_frames: int = 16):
    model.eval()
    x = to_chunks(video_to_tensor(val_videos, device), chunk_frames)
    recon, mean, _ = model(x, sample=False)
    p = psnr(recon, x).mean().item()
    pf = psnr(recon, x, foreground_mask(x)).mean().item()
    model.train()
    return {"val_psnr": p, "val_psnr_fg": pf}


@torch.no_grad()
def latent_stats(model, split_videos: np.ndarray, device, chunk_frames: int = 16):
    """Per-channel mean/std of latent means; the generator (M2) normalises latents with these."""
    model.eval()
    mean, _ = model.encode(to_chunks(video_to_tensor(split_videos, device), chunk_frames))
    return {"mean": mean.mean(dim=(0, 2, 3, 4)).cpu(), "std": mean.std(dim=(0, 2, 3, 4)).cpu()}


def main(argv=None):
    d = VAETrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/vae")
    ap.add_argument("--steps", type=int, default=d.steps)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--n-chunks", type=int, default=d.n_chunks)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    a = ap.parse_args(argv)

    tc = dataclasses.replace(
        d, steps=a.steps, batch_size=a.batch_size, n_chunks=a.n_chunks, lr=a.lr, seed=a.seed,
        num_workers=a.num_workers, eval_every=a.eval_every, ckpt_every=a.ckpt_every,
    )
    vc, dc = VAEConfig(), DataConfig()
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    seed_everything(tc.seed)
    os.makedirs(a.out, exist_ok=True)
    log = JsonlLogger(os.path.join(a.out, "log.jsonl"))

    model = VideoVAE(vc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.99))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, last = 0, os.path.join(a.out, "vae_last.pt")
    if os.path.exists(last):
        ck = load_checkpoint(last, map_location=str(device))
        model.load_state_dict(ck["state"]["model"])
        opt.load_state_dict(ck["state"]["opt"])
        step = ck["state"]["step"]
        print(f"resumed from step {step}")
    print(f"VAE params: {n_params(model) / 1e6:.2f}M | device {device} | amp {use_amp}")

    ds = VideoOnly("train", tc.steps * tc.batch_size, tc.n_chunks, tc.seed, dc)
    loader = DataLoader(Subset(ds, range(step * tc.batch_size, len(ds))), batch_size=tc.batch_size,
                        num_workers=tc.num_workers, drop_last=True, persistent_workers=tc.num_workers > 0)
    val_videos = np.stack([make_clip("val", i, 2, dc).video for i in range(24)])
    cfg_dict = {"vae": dataclasses.asdict(vc), "train": dataclasses.asdict(tc), "data": dataclasses.asdict(dc)}

    def save(path):
        save_checkpoint(path, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, seed=tc.seed, config=cfg_dict)

    model.train()
    t0, acc = time.time(), {}
    for batch in loader:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        x = to_chunks(video_to_tensor(batch, device), dc.chunk_frames)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            recon, mean, logvar = model(x)
        loss, parts = vae_loss(x, recon.float(), mean.float(), logvar.float(), tc)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(opt)
        scaler.update()
        step += 1
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v
        if step % tc.log_every == 0:
            m = {k: v / tc.log_every for k, v in acc.items()}
            acc = {}
            m.update(lr=lr_at(step, tc), grad_norm=float(gn), sec_per_step=(time.time() - t0) / tc.log_every)
            t0 = time.time()
            if step % tc.eval_every == 0:
                m.update(quick_eval(model, val_videos, device, dc.chunk_frames))
            log.log(step, **m)
            print(f"step {step}/{tc.steps} " + " ".join(f"{k}={v:.4g}" for k, v in m.items()), flush=True)
        if step % tc.ckpt_every == 0:
            save(last)
        if step >= tc.steps:
            break
    save(last)
    stats_videos = np.stack([make_clip("val", 1000 + i, 2, dc).video for i in range(64)])
    stats = latent_stats(model, stats_videos, device, dc.chunk_frames)
    save_checkpoint(os.path.join(a.out, "vae_final.pt"),
                    {"model": model.state_dict(), "step": step, "latent_stats": stats}, seed=tc.seed, config=cfg_dict)
    print("done. latent std per channel:", [round(v, 3) for v in stats["std"].tolist()])
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
