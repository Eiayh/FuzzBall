"""M1 decoder gate: can the autoencoder reconstruct held-out clips well enough that the
objects, their colours and their motion survive?

    python -m fuzzball.eval.gate_m1 --ckpt runs/vae/vae_final.pt --split test --n 200

Gate (SPEC §8, provisional): PSNR >= 30 dB, and the hand-written trackers score
>= 95% of their score on the original videos when run on the reconstructions.
Also reports foreground PSNR, SSIM, chunk-seam ratio, peak memory and speed.
Tune tracker thresholds on --split val, then report the gate on --split test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

from ..config import DataConfig, VAEConfig
from ..data.fuzzshapes import make_clip
from ..models.vae import VideoVAE, n_params, tensor_to_video, video_to_tensor
from ..utils import load_checkpoint, write_png
from .adherence import adherence
from .recon_metrics import foreground_mask, psnr, seam_ratio, ssim
from .trackers import TrackerConfig

ATTRS = ("shape", "color", "motion", "speed")


def reconstruct(model, videos_uint8: np.ndarray, device, chunk_frames: int):
    x = video_to_tensor(videos_uint8, device)
    z = model.encode_video(x, chunk_frames)  # deterministic: latent means
    return x, model.decode_video(z)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-chunks", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--psnr-bar", type=float, default=30.0)
    ap.add_argument("--retention-bar", type=float, default=0.95)
    ap.add_argument("--fg-thresh", type=float, default=TrackerConfig.fg_thresh)
    ap.add_argument("--tri-max-fill", type=float, default=TrackerConfig.tri_max_fill)
    ap.add_argument("--circle-max-fill", type=float, default=TrackerConfig.circle_max_fill)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--grid", default=None, help="write an original-vs-reconstruction PNG here")
    a = ap.parse_args(argv)

    dc = DataConfig()
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    ck = load_checkpoint(a.ckpt, map_location=str(device))
    cfg = ck["meta"]["config"]
    model = VideoVAE(VAEConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["vae"].items()})).to(device).eval()
    model.load_state_dict(ck["state"]["model"])
    tcfg = TrackerConfig(fg_thresh=a.fg_thresh, tri_max_fill=a.tri_max_fill, circle_max_fill=a.circle_max_fill)

    P, PF, S, SEAM = [], [], [], []
    orig, rec = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    grid_rows, t_dec = [], 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for b0 in range(0, a.n, a.batch_size):
        clips = [make_clip(a.split, i, a.n_chunks, dc) for i in range(b0, min(a.n, b0 + a.batch_size))]
        vids = np.stack([c.video for c in clips])
        t = time.time()
        x, y = reconstruct(model, vids, device, dc.chunk_frames)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_dec += time.time() - t
        P += psnr(y, x).tolist()
        PF += psnr(y, x, foreground_mask(x)).tolist()
        S += ssim(y, x).tolist()
        SEAM.append(seam_ratio(y.cpu(), x.cpu(), dc.chunk_frames))
        rv = tensor_to_video(y).astype(np.float32) / 255.0
        for c, r in zip(clips, rv):
            for tag, vid, tally in (("o", c.video, orig), ("r", r, rec)):
                for ck_ in adherence(vid, c.truth.prompt, dc, tcfg).checks:
                    tally[ck_.attr][0] += ck_.ok
                    tally[ck_.attr][1] += 1
        if a.grid and len(grid_rows) < 4:
            for c, r in list(zip(clips, tensor_to_video(y)))[: 4 - len(grid_rows)]:
                idx = np.linspace(0, c.video.shape[0] - 1, 12).astype(int)
                grid_rows += [np.concatenate([c.video[i] for i in idx], axis=1), np.concatenate([r[i] for i in idx], axis=1)]
    if a.grid:
        write_png(a.grid, np.concatenate([np.pad(r, ((0, 2), (0, 0), (0, 0)), constant_values=60) for r in grid_rows], axis=0))

    def rate(t, keys=ATTRS):
        ok, tot = sum(t[k][0] for k in keys), sum(t[k][1] for k in keys)
        return ok / tot if tot else float("nan")

    ro, rr = rate(orig), rate(rec)
    retention = rr / ro
    res = {
        "split": a.split, "n_clips": a.n, "n_chunks": a.n_chunks, "params_M": n_params(model) / 1e6,
        "psnr_db": float(np.mean(P)), "psnr_db_min": float(np.min(P)), "psnr_fg_db": float(np.mean(PF)),
        "ssim": float(np.mean(S)), "seam_ratio": float(np.nanmean(SEAM)),
        "tracker_original": ro, "tracker_recon": rr, "tracker_retention": retention,
        "tracker_recon_by_attr": {k: rec[k][0] / rec[k][1] for k in ATTRS if rec[k][1]},
        "decode_sec_per_clip": t_dec / a.n,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "tracker_cfg": {"fg_thresh": a.fg_thresh, "tri_max_fill": a.tri_max_fill, "circle_max_fill": a.circle_max_fill},
        "ckpt_step": ck["state"].get("step"),
    }
    print(f"M1 decoder gate on {a.split} ({a.n} clips x {a.n_chunks} chunks, ckpt step {res['ckpt_step']}):")
    print(f"  PSNR {res['psnr_db']:.2f} dB (worst clip {res['psnr_db_min']:.2f}) | foreground PSNR {res['psnr_fg_db']:.2f} dB | SSIM {res['ssim']:.4f}")
    print(f"  chunk-seam ratio {res['seam_ratio']:.2f} (about 1 = no visible seams)")
    print(f"  trackers: originals {ro:.4f}, reconstructions {rr:.4f}, retention {retention:.4f}")
    print("  reconstruction by attribute: " + " | ".join(f"{k} {v:.4f}" for k, v in res["tracker_recon_by_attr"].items()))
    print(f"  decode speed {res['decode_sec_per_clip'] * 1000:.0f} ms/clip ({a.n_chunks} chunks) on {device}")
    ok = res["psnr_db"] >= a.psnr_bar and retention >= a.retention_bar
    print(f"GATE (PSNR >= {a.psnr_bar}, retention >= {a.retention_bar}):", "PASS" if ok else "FAIL")
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        json.dump(res | {"gate_pass": bool(ok)}, open(a.out_json, "w"), indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
