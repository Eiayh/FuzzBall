"""Write a contact sheet of FuzzShapes clips: one row per clip, a few frames per chunk.

    python scripts/preview_fuzzshapes.py --split train --n-chunks 3 --rows 6 --out _preview/sheet.png

Captions are printed to stdout (row order matches the image).
"""
from __future__ import annotations

import argparse

import numpy as np

from fuzzball.data.fuzzshapes import make_clip
from fuzzball.utils import write_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-chunks", type=int, default=3)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames-per-chunk", type=int, default=4)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out", default="_preview/sheet.png")
    a = ap.parse_args()

    rows = []
    for r in range(a.rows):
        clip = make_clip(a.split, a.start + r, a.n_chunks)
        print(f"row {r} (index {a.start + r}): {clip.caption}")
        F = clip.video.shape[0] // a.n_chunks
        idx = [k * F + j * (F - 1) // (a.frames_per_chunk - 1) for k in range(a.n_chunks) for j in range(a.frames_per_chunk)]
        tiles = []
        for t, i in enumerate(idx):
            tile = np.pad(clip.video[i], ((0, 0), (0, 2), (0, 0)), constant_values=60)  # thin separator
            if t % a.frames_per_chunk == 0:  # chunk boundary marker
                tile[:, :1] = (255, 255, 255)
            tiles.append(tile)
        rows.append(np.concatenate(tiles, axis=1))
    sheet = np.concatenate([np.pad(r, ((0, 2), (0, 0), (0, 0)), constant_values=60) for r in rows], axis=0)
    sheet = sheet.repeat(a.scale, axis=0).repeat(a.scale, axis=1)
    write_png(a.out, sheet)
    print("wrote", a.out, sheet.shape)


if __name__ == "__main__":
    main()
