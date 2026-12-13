"""Train the one-chunk text-to-latent generator (M2, arm A / chunk 0).

    python -m fuzzball.train.train_gen --vae-ckpt runs/vae/vae_final.pt --out runs/gen

The VAE is frozen; latents are computed on the fly and normalised with the VAE's stored stats.
Resumable via <out>/gen_last.pt. Samples use the EMA weights.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..config import DataConfig, GenTrainConfig, GeneratorConfig
from ..data.fuzzshapes import make_clip
from ..data.vocab import Vocab, max_tokens
from ..eval.adherence import adherence_summary
from ..models.generator import ChunkGenerator, flow_matching_loss
from ..models.vae import n_params, video_to_tensor
from ..sample import generate_chunks, load_vae, null_ids
from ..utils import JsonlLogger, load_checkpoint, save_checkpoint, seed_everything


class CaptionedChunks(Dataset):
    def __init__(self, split, length, n_chunks, seed, vocab, cfg=DataConfig()):
        self.split, self.length, self.n_chunks, self.seed, self.vocab, self.cfg = split, length, n_chunks, seed, vocab, cfg
        self.max_len = max_tokens(n_chunks)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        c = make_clip(self.split, i, self.n_chunks, self.cfg, self.seed)
        return c.video, self.vocab.encode(c.caption, self.max_len)


def lr_at(step, tc: GenTrainConfig):
    if step < tc.warmup:
        return tc.lr * (step + 1) / tc.warmup
    p = (step - tc.warmup) / max(1, tc.steps - tc.warmup)
    return tc.lr * (tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)


def main(argv=None):
    d = GenTrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--out", default="runs/gen")
    ap.add_argument("--steps", type=int, default=d.steps)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=d.log_every)
    ap.add_argument("--gen-dim", type=int, default=GeneratorConfig.dim)
    ap.add_argument("--gen-depth", type=int, default=GeneratorConfig.depth)
    ap.add_argument("--val-n", type=int, default=32, help="prompts for the periodic adherence check")
    ap.add_argument("--eval-steps", type=int, default=20, help="Euler steps for the periodic check")
    a = ap.parse_args(argv)
    tc = dataclasses.replace(d, steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=a.seed,
                             num_workers=a.num_workers, eval_every=a.eval_every, ckpt_every=a.ckpt_every, log_every=a.log_every)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    seed_everything(tc.seed)
    os.makedirs(a.out, exist_ok=True)
    log = JsonlLogger(os.path.join(a.out, "log.jsonl"))
    dc, vocab = DataConfig(), Vocab()

    vae, vc, lnorm = load_vae(a.vae_ckpt, device)
    with torch.no_grad():
        lshape = tuple(vae.encode(torch.zeros(1, 3, dc.chunk_frames, dc.height, dc.width, device=device))[0].shape[1:])
    gc = GeneratorConfig(latent_shape=lshape, vocab_size=len(vocab), dim=a.gen_dim, depth=a.gen_depth)
    model = ChunkGenerator(gc).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.99))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, last = 0, os.path.join(a.out, "gen_last.pt")
    if os.path.exists(last):
        ck = load_checkpoint(last, map_location=str(device))
        model.load_state_dict(ck["state"]["model"]); ema.load_state_dict(ck["state"]["ema"]); opt.load_state_dict(ck["state"]["opt"])
        step = ck["state"]["step"]
        print(f"resumed from step {step}")
    print(f"generator params: {n_params(model) / 1e6:.2f}M | latent {lshape} | device {device} | amp {use_amp}")

    ds = CaptionedChunks("train", tc.steps * tc.batch_size, tc.n_chunks, tc.seed, vocab, dc)
    loader = DataLoader(Subset(ds, range(step * tc.batch_size, len(ds))), batch_size=tc.batch_size, num_workers=tc.num_workers,
                        drop_last=True, persistent_workers=tc.num_workers > 0)
    val = [make_clip("val", i, 1, dc) for i in range(a.val_n)]
    val_caps, val_prompts = [c.caption for c in val], [c.truth.prompt for c in val]
    null = null_ids(vocab, ds.max_len, device)
    cfg_dict = {"gen": dataclasses.asdict(gc), "train": dataclasses.asdict(tc), "vae_ckpt": os.path.abspath(a.vae_ckpt)}

    def save(path, final=False):
        st = {"ema": ema.state_dict(), "step": step, "gen_cfg": dataclasses.asdict(gc)} if final else \
             {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}
        save_checkpoint(path, st, seed=tc.seed, config=cfg_dict)

    model.train()
    t0, acc = time.time(), {}
    for video, ids in loader:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z = lnorm.normalize(vae.encode(video_to_tensor(video, device))[0].float())
        ids = ids.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss, parts = flow_matching_loss(model, z, ids, null_ids=null, p_uncond=tc.p_uncond, t_logit_std=tc.t_logit_std)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(opt); scaler.update()
        step += 1
        ema_update(ema, model, min(tc.ema_decay, (1 + step) / (10 + step)))
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v
        if step % tc.log_every == 0:
            m = {k: v / tc.log_every for k, v in acc.items()}
            acc = {}
            m.update(lr=lr_at(step, tc), grad_norm=float(gn), sec_per_step=(time.time() - t0) / tc.log_every)
            t0 = time.time()
            if step % tc.eval_every == 0:
                for s in (1.0, 2.0):
                    vids = generate_chunks(ema, vae, lnorm, vocab, val_caps, steps=a.eval_steps, cfg_scale=s, seed=0)
                    r = adherence_summary(vids, val_prompts, dc)
                    m.update({f"val_adh_cfg{s:g}": r["overall"], **{f"val_adh_{k}_cfg{s:g}": r[k] for k in ("shape", "color", "motion") if k in r}})
                model.train()
            log.log(step, **m)
            print(f"step {step}/{tc.steps} " + " ".join(f"{k}={v:.4g}" for k, v in m.items()), flush=True)
        if step % tc.ckpt_every == 0:
            save(last)
        if step >= tc.steps:
            break
    save(last)
    save(os.path.join(a.out, "gen_final.pt"), final=True)
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
