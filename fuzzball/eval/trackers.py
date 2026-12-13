"""Hand-written object detector/tracker for FuzzShapes videos. No learned parts.

Pipeline per video: foreground threshold -> connected components -> per-component
(centroid, area, bbox fill ratio, nearest palette colour) -> frame-to-frame
assignment by centroid distance. Thresholds live in TrackerConfig so they can be
retuned for blurry reconstructions/samples (M1+) without touching the logic.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..data.grammar import COLOR_NAMES, COLORS, SHAPES

_PAL = np.array([COLORS[c] for c in COLOR_NAMES], dtype=np.float32) / 255.0


@dataclass(frozen=True)
class TrackerConfig:
    fg_thresh: float = 0.35  # a pixel is foreground if its max channel >= this (video in [0,1])
    min_area: int = 20  # ignore smaller components (noise)
    tri_max_fill: float = 0.62  # bbox fill ratio: < this -> triangle (~0.5)
    circle_max_fill: float = 0.90  # < this -> circle (~0.7-0.8); else square (1.0)
    still_speed: float = 0.3  # px/frame below which a chunk counts as "still" (slowest speed is 0.75)
    missing_penalty: float = 50.0  # assignment cost of a missing detection


@dataclass
class Detection:
    cx: float
    cy: float
    area: int
    fill: float
    color: int  # index into COLOR_NAMES
    shape: int  # index into SHAPES


@dataclass
class Tracks:
    pos: np.ndarray  # (n, T, 2) NaN where missing
    color: np.ndarray  # (n, T) int, -1 missing
    shape: np.ndarray  # (n, T) int, -1 missing
    area: np.ndarray  # (n, T) int, 0 missing


def _as_float01(video: np.ndarray) -> np.ndarray:
    v = np.asarray(video)
    return v.astype(np.float32) / 255.0 if v.dtype == np.uint8 else v.astype(np.float32)


def classify_shape(fill: float, cfg: TrackerConfig = TrackerConfig()) -> int:
    if fill < cfg.tri_max_fill:
        return SHAPES.index("triangle")
    if fill < cfg.circle_max_fill:
        return SHAPES.index("circle")
    return SHAPES.index("square")


def detect(frame: np.ndarray, cfg: TrackerConfig = TrackerConfig()) -> list[Detection]:
    """Detect objects in one (H,W,3) frame (uint8 or float in [0,1])."""
    f = _as_float01(frame)
    labels, n = ndimage.label(f.max(axis=-1) >= cfg.fg_thresh)
    if n == 0:
        return []
    H, W = labels.shape
    ys, xs = np.mgrid[0:H, 0:W]
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n + 1)
    cx = np.bincount(flat, weights=(xs.ravel() + 0.5), minlength=n + 1)
    cy = np.bincount(flat, weights=(ys.ravel() + 0.5), minlength=n + 1)
    rgb = np.stack([np.bincount(flat, weights=f[..., c].ravel(), minlength=n + 1) for c in range(3)], axis=1)
    boxes = ndimage.find_objects(labels)
    out = []
    for lab in range(1, n + 1):
        a = int(area[lab])
        if a < cfg.min_area:
            continue
        sl = boxes[lab - 1]
        bbox = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
        fill = a / bbox
        mean_rgb = rgb[lab] / a
        color = int(np.argmin(((_PAL - mean_rgb) ** 2).sum(axis=1)))
        out.append(Detection(cx[lab] / a, cy[lab] / a, a, fill, color, classify_shape(fill, cfg)))
    return out


def _assign(prev: np.ndarray, dets: list[Detection], penalty: float) -> list[int | None]:
    """Assign detections to tracks (injective, partial) minimising total distance."""
    n = len(prev)
    padded: list[int | None] = list(range(len(dets))) + [None] * max(0, n - len(dets))
    best, best_cost = None, np.inf
    for perm in set(itertools.permutations(padded, n)):
        cost = 0.0
        for i, j in enumerate(perm):
            cost += penalty if j is None else float(np.hypot(prev[i, 0] - dets[j].cx, prev[i, 1] - dets[j].cy))
        if cost < best_cost:
            best, best_cost = perm, cost
    return list(best)


def track_video(video: np.ndarray, n_objects: int, cfg: TrackerConfig = TrackerConfig()) -> Tracks:
    """Track n_objects through a (T,H,W,3) video. Identity follows position, not colour,
    so colour changes do not break tracks. Frames before the first frame that shows
    all n_objects are left missing."""
    T = len(video)
    pos = np.full((n_objects, T, 2), np.nan)
    color = np.full((n_objects, T), -1, dtype=np.int64)
    shape = np.full((n_objects, T), -1, dtype=np.int64)
    area = np.zeros((n_objects, T), dtype=np.int64)
    last = None
    for t in range(T):
        dets = sorted(detect(video[t], cfg), key=lambda d: -d.area)[:n_objects]
        if last is None:
            if len(dets) < n_objects:
                continue
            dets = sorted(dets, key=lambda d: (d.cx, d.cy))
            assign = list(range(n_objects))
        else:
            assign = _assign(last, dets, cfg.missing_penalty)
        for i, j in enumerate(assign):
            if j is None:
                continue
            d = dets[j]
            pos[i, t], color[i, t], shape[i, t], area[i, t] = (d.cx, d.cy), d.color, d.shape, d.area
            if last is None:
                last = np.zeros((n_objects, 2))
            last[i] = (d.cx, d.cy)
    return Tracks(pos, color, shape, area)
