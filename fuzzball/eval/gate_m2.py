"""M2 one-chunk gate: does text-conditioned generation produce the requested scene?

    python -m fuzzball.eval.gate_m2 --vae-ckpt runs/vae/vae_final.pt --gen-ckpt runs/gen/gen_final.pt --split val

Generates one chunk per held-out caption, decodes it, and scores each *stated* attribute with the
hand-written trackers. The ceiling is what the same trackers score on the VAE's own reconstruction
of the ground-truth clips (a generator cannot beat its decoder). Tune the guidance scale on `val`,
then report that scale on `test` and `test_comp` (held-out colour/shape combos).

Gate (SPEC §8, provisional): every attribute >= 0.90 at the best guidance scale.
Also prints a first look at diversity on prompts that leave the colour unstated.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from ..config import DataConfig
from ..data.fuzzshapes import make_clip
from ..data.grammar import COLOR_NAMES
from ..models.vae import n_params, tensor_to_video, video_to_tensor
from ..sample import generate_chunks, load_generator, load_vae
from ..utils import write_png
from .adherence import adherence_summary
from .trackers import track_video

ATTRS = ("shape", "color", "motion", "speed")


def diversity_first_look(gen, vae, lnorm, vocab, split, dc, n_prompts, n_samples, steps, cfg_scale, seed):
    """Single-object prompts with unstated colour: how many different colours do repeated samples show?"""
    prompts, caps = [], []
    i = 0
    while len(prompts) < n_prompts and i < 2000:
        c = make_clip(split, i, 1, dc)
        i += 1
        if len(c.truth.prompt.objects) == 1 and c.truth.prompt.objects[0].color is None:
            prompts.append(c)
            caps.append(c.caption)
    distinct, collapsed = [], 0
    for c in prompts:
        vids = generate_chunks(gen, vae, lnorm, vocab, [c.caption] * n_samples, steps=steps, cfg_scale=cfg_scale, seed=seed)
        seen = set()
        for v in vids:
            col = track_video(v, 1).color[0]
            col = col[col >= 0]
            if col.size:
                seen.add(int(np.bincount(col).argmax()))
        distinct.append(len(seen))
        collapsed += len(seen) <= 1
    return {"prompts": len(prompts), "samples_per_prompt": n_samples,
            "mean_distinct_colours": float(np.mean(distinct)) if distinct else float("nan"),
            "uniform_expectation": len(COLOR_NAMES) * (1 - (1 - 1 / len(COLOR_NAMES)) ** n_samples),
            "collapsed_prompts": collapsed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg-scales", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bar", type=float, default=0.90)
    ap.add_argument("--diversity-prompts", type=int, default=16)
    ap.add_argument("--diversity-samples", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--grid", default=None, help="PNG of generated frames for the first prompts (best scale)")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args(argv)

    from ..data.vocab import Vocab

    dc, vocab = DataConfig(), Vocab()
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    vae, _, lnorm = load_vae(a.vae_ckpt, device)
    gen, gc, step = load_generator(a.gen_ckpt, device)
    clips = [make_clip(a.split, i, 1, dc) for i in range(a.n)]
    caps, prompts = [c.caption for c in clips], [c.truth.prompt for c in clips]

    gt = np.stack([c.video for c in clips])
    with torch.no_grad():
        recon = np.concatenate([tensor_to_video(vae.decode_video(vae.encode_video(video_to_tensor(gt[b : b + 32], device))))
                                for b in range(0, len(gt), 32)])
    ceiling = adherence_summary(recon.astype(np.float32) / 255.0, prompts, dc)

    results, vids_by_scale = {}, {}
    for s in a.cfg_scales:
        vids = generate_chunks(gen, vae, lnorm, vocab, caps, steps=a.steps, cfg_scale=s, seed=a.seed)
        vids_by_scale[s] = vids
        results[s] = adherence_summary(vids.astype(np.float32) / 255.0, prompts, dc)

    print(f"M2 one-chunk gate on {a.split} ({a.n} prompts, generator step {step}, {n_params(gen) / 1e6:.1f}M params, {a.steps} Euler steps):")
    print("  attribute        " + " ".join(f"{k:>8s}" for k in ATTRS) + "  overall")
    row = lambda name, r: print(f"  {name:16s} " + " ".join(f"{r.get(k, float('nan')):8.3f}" for k in ATTRS) + f"  {r['overall']:.3f}")  # noqa: E731
    row("ceiling (recon)", ceiling)
    for s in a.cfg_scales:
        row(f"generated cfg={s:g}", results[s])
    best = max(a.cfg_scales, key=lambda s: min(results[s].get(k, 1.0) for k in ATTRS))
    worst_attr = min(ATTRS, key=lambda k: results[best].get(k, 1.0))
    div = diversity_first_look(gen, vae, lnorm, vocab, a.split, dc, a.diversity_prompts, a.diversity_samples, a.steps, a.cfg_scales[0], a.seed)
    print(f"  diversity (unstated-colour prompts, cfg={a.cfg_scales[0]:g}): mean distinct colours {div['mean_distinct_colours']:.2f} "
          f"of {div['samples_per_prompt']} samples (uniform expectation {div['uniform_expectation']:.2f}); collapsed prompts {div['collapsed_prompts']}/{div['prompts']}")
    ok = all(results[best].get(k, 1.0) >= a.bar for k in ATTRS)
    print(f"  best guidance scale: {best:g}; weakest attribute: {worst_attr} ({results[best].get(worst_attr, float('nan')):.3f})")
    print(f"GATE (every attribute >= {a.bar}):", "PASS" if ok else "FAIL")

    if a.grid:
        rows = []
        for v in vids_by_scale[best][:6]:
            idx = np.linspace(0, v.shape[0] - 1, 8).astype(int)
            rows.append(np.pad(np.concatenate([v[i] for i in idx], axis=1), ((0, 2), (0, 0), (0, 0)), constant_values=60))
        write_png(a.grid, np.concatenate(rows, axis=0))
        print("  captions (row order):", *[f"\n    {i}: {c}" for i, c in enumerate(caps[:6])])
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        json.dump({"split": a.split, "n": a.n, "gen_step": step, "ceiling": ceiling,
                   "results": {str(k): v for k, v in results.items()}, "best_cfg": best, "diversity": div, "gate_pass": bool(ok)},
                  open(a.out_json, "w"), indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
