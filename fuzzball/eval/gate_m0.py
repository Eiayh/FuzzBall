"""M0 gate: do the hand-written trackers recover ground truth on clean FuzzShapes clips?

    python -m fuzzball.eval.gate_m0 --n 300

Prints per-attribute adherence of ground-truth videos against their own captions
(should be ~100%), tracker robustness under mild noise, and dataset determinism.
Exit code 1 if the gate (>= 99% overall on clean clips) fails.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict

import numpy as np

from ..data.fuzzshapes import make_clip, uses_heldout
from .adherence import adherence

ATTRS = ("shape", "color", "motion", "speed")


def run(n: int, chunk_counts=(1, 2, 3, 6), splits=("train", "val", "test", "test_comp"), noise_sigma: float = 0.05):
    tally = defaultdict(lambda: [0, 0])
    noisy = [0, 0]
    rng = np.random.default_rng(0)
    for split in splits:
        for nc in chunk_counts:
            for i in range(n):
                c = make_clip(split, i, nc)
                for ck in adherence(c.video, c.truth.prompt).checks:
                    for key in (("all", ck.attr), (f"{split}", ck.attr), (f"chunks={nc}", ck.attr)):
                        tally[key][0] += ck.ok
                        tally[key][1] += 1
                if i < n // 5:  # noisy subset (float video in [0,1])
                    nv = np.clip(c.video / 255.0 + rng.normal(0, noise_sigma, c.video.shape), 0, 1).astype(np.float32)
                    for ck in adherence(nv, c.truth.prompt).checks:
                        noisy[0] += ck.ok
                        noisy[1] += 1
    return tally, noisy


def determinism_digest(n: int = 50) -> str:
    h = hashlib.sha256()
    for split in ("train", "test_comp"):
        for i in range(n):
            c = make_clip(split, i, 3)
            h.update(c.caption.encode())
            h.update(c.video.tobytes())
    return h.hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="clips per (split, n_chunks)")
    args = ap.parse_args(argv)

    tally, noisy = run(args.n)
    print(f"Clean ground-truth clips, adherence vs own caption (n={args.n} per split x chunk-count):")
    for group in ("all", "train", "val", "test", "test_comp", "chunks=1", "chunks=2", "chunks=3", "chunks=6"):
        cells = []
        for a in ATTRS:
            ok, tot = tally[(group, a)]
            cells.append(f"{a} {100 * ok / tot:6.2f}% ({tot})" if tot else f"{a}   n/a")
        print(f"  {group:10s} " + " | ".join(cells))
    ok = sum(tally[("all", a)][0] for a in ATTRS)
    tot = sum(tally[("all", a)][1] for a in ATTRS)
    print(f"Overall clean: {100 * ok / tot:.3f}% ({ok}/{tot})")
    print(f"Noisy (sigma=0.05) subset: {100 * noisy[0] / noisy[1]:.2f}% ({noisy[1]} checks)")
    print(f"Determinism digest (should be identical across runs/machines): {determinism_digest()}")
    held = sum(uses_heldout(make_clip("test_comp", i, 2).truth) for i in range(50))
    print(f"test_comp clips using held-out combos: {held}/50")
    passed = ok / tot >= 0.99
    print("GATE:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
