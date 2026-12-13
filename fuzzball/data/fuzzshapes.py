"""FuzzShapes: procedural, captioned, deterministic shape videos with ground truth.

Everything is a pure function of (split, index, n_chunks, base_seed, cfg).

Physics: position p(0)=start; p(t) = p(t-1) + v[chunk(t)], so within every chunk
the object makes 15 steps of that chunk's velocity (chunk k's first frame is
already moving with chunk k's velocity). Colour changes take effect on a chunk's
first frame. Image coordinates: +x right, +y down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DataConfig
from .grammar import (
    COLOR_NAMES,
    COLORS,
    DIRECTIONS,
    SHAPES,
    ClipPrompt,
    Event,
    ObjectPrompt,
    render_caption,
    validate_prompt,
)
from .vocab import Vocab, max_tokens

# Colour/shape combinations never seen in train/val; used by the compositional test split.
HELDOUT_COMBOS = frozenset({("blue", "triangle"), ("yellow", "circle"), ("magenta", "square")})
SPLITS = {"train": 0, "val": 1, "test": 2, "test_comp": 3}
PALETTE = np.array([COLORS[c] for c in COLOR_NAMES], dtype=np.uint8)
_DIR_VEC = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}


@dataclass(frozen=True)
class ClipTruth:
    """A caption plus the hidden values the caption leaves open."""

    prompt: ClipPrompt
    colors0: tuple[str, ...]  # realised initial colour per object
    speeds: tuple[str, ...]  # realised speed name per object
    starts: np.ndarray = None  # (n_obj, 2) float, centre x, y at frame 0

    @property
    def n_chunks(self) -> int:
        return self.prompt.n_chunks


@dataclass
class Clip:
    split: str
    index: int
    truth: ClipTruth
    caption: str
    video: np.ndarray  # (T, H, W, 3) uint8
    positions: np.ndarray  # (n_obj, T, 2) float, centre x, y
    colors: np.ndarray  # (n_obj, T) int index into COLOR_NAMES


# ----------------------------------------------------------------------------- physics


def _offsets(moves, speed_px: float, cfg: DataConfig) -> np.ndarray:
    F = cfg.chunk_frames
    T = len(moves) * F
    v = np.zeros((T, 2))
    for t in range(1, T):
        d = moves[t // F]
        if d is not None:
            v[t] = np.array(_DIR_VEC[d]) * speed_px
    return np.cumsum(v, axis=0)


def _start_box(off: np.ndarray, cfg: DataConfig):
    lo, hi = np.array(cfg.center_lo), np.array(cfg.center_hi)
    return lo - off.min(axis=0), hi - off.max(axis=0)  # (xlo,ylo), (xhi,yhi)


def realized_colors(truth: ClipTruth) -> list[list[str]]:
    """Colour name per object per chunk."""
    out = []
    for o, c0 in zip(truth.prompt.objects, truth.colors0):
        cur, row = c0, []
        for ev in o.events:
            cur = ev.recolor or cur
            row.append(cur)
        out.append(row)
    return out


def trajectory(truth: ClipTruth, cfg: DataConfig = DataConfig()):
    """Ground-truth (positions (n,T,2), colour idx (n,T))."""
    F = cfg.chunk_frames
    pos, col = [], []
    chunk_colors = realized_colors(truth)
    for i, o in enumerate(truth.prompt.objects):
        off = _offsets([e.move for e in o.events], cfg.speed_px(truth.speeds[i]), cfg)
        pos.append(truth.starts[i][None, :] + off)
        col.append(np.repeat([COLOR_NAMES.index(c) for c in chunk_colors[i]], F))
    return np.stack(pos), np.stack(col)


def uses_heldout(truth: ClipTruth) -> bool:
    for o, row in zip(truth.prompt.objects, realized_colors(truth)):
        if any((c, o.shape) in HELDOUT_COMBOS for c in row):
            return True
    return False


# ----------------------------------------------------------------------------- sampling


def _sample_truth(rng: np.random.Generator, cfg: DataConfig, n_chunks: int, mode: str) -> ClipTruth:
    """mode: 'exclude' (no held-out colour/shape combos), 'any', or 'include' (at least one)."""
    r = cfg.radius
    F = cfg.chunk_frames

    def allowed(color: str, shape: str) -> bool:
        return not (mode == "exclude" and (color, shape) in HELDOUT_COMBOS)

    for _ in range(1000):
        n_obj = 2 if rng.random() < cfg.p_two_objects else 1
        shapes = [SHAPES[rng.integers(3)] for _ in range(n_obj)]
        same_shape = n_obj == 2 and shapes[0] == shapes[1]

        # --- motion (per object; rejection-sampled so the whole clip fits on the canvas)
        speeds, speed_stated, moves, boxes = [], [], [], []
        for _i in range(n_obj):
            stated = rng.random() < cfg.p_speed_stated
            speed = ("slow", "fast")[rng.integers(2)] if stated else ("slow", "normal", "fast")[rng.integers(3)]
            mv, box = None, None
            for _try in range(500):
                cand = [None if rng.random() < cfg.p_still else DIRECTIONS[rng.integers(4)] for _ in range(n_chunks)]
                lo, hi = _start_box(_offsets(cand, cfg.speed_px(speed), cfg), cfg)
                if np.all(lo <= hi):
                    mv, box = cand, (lo, hi)
                    break
            if mv is None:  # fall back to standing still (always feasible)
                mv = [None] * n_chunks
                box = _start_box(_offsets(mv, 0.0, cfg), cfg)
            if not any(mv):
                stated, speed = False, "normal"
            speeds.append(speed)
            speed_stated.append(stated)
            moves.append(mv)
            boxes.append(box)

        # --- start positions (two objects must stay apart at every frame)
        offs = [_offsets(moves[i], cfg.speed_px(speeds[i]), cfg) for i in range(n_obj)]
        starts = None
        for _try in range(60):
            cand = np.stack([rng.uniform(boxes[i][0], boxes[i][1]) for i in range(n_obj)])
            if n_obj == 2:
                pa, pb = cand[0] + offs[0], cand[1] + offs[1]
                if np.abs(pa - pb).max(axis=1).min() < 2 * r + cfg.min_gap:
                    continue
            starts = cand
            break
        if starts is None:
            continue

        # --- colours: distinct at all times; never a held-out combo in 'exclude' mode
        colors0: list[str] = []
        for i in range(n_obj):
            opts = [c for c in COLOR_NAMES if allowed(c, shapes[i]) and c not in colors0]
            if not opts:
                break
            colors0.append(opts[rng.integers(len(opts))])
        if len(colors0) < n_obj:
            continue
        color_stated = [same_shape or rng.random() >= cfg.p_color_unstated for _ in range(n_obj)]

        cur = list(colors0)
        recolors = [[None] * n_chunks for _ in range(n_obj)]
        for k in range(1, n_chunks):
            for i in range(n_obj):
                if rng.random() < cfg.p_recolor:
                    opts = [c for c in COLOR_NAMES if allowed(c, shapes[i]) and c not in cur]
                    if opts:
                        cur[i] = opts[rng.integers(len(opts))]
                        recolors[i][k] = cur[i]

        objs = tuple(
            ObjectPrompt(
                shape=shapes[i],
                color=colors0[i] if color_stated[i] else None,
                speed=speeds[i] if speed_stated[i] else None,
                events=tuple(Event(recolors[i][k], moves[i][k]) for k in range(n_chunks)),
            )
            for i in range(n_obj)
        )
        prompt = ClipPrompt(objs)
        validate_prompt(prompt)
        truth = ClipTruth(prompt, tuple(colors0), tuple(speeds), starts)
        if mode == "include" and not uses_heldout(truth):
            continue
        return truth
    raise RuntimeError("could not sample a valid clip; check DataConfig")


# ----------------------------------------------------------------------------- rendering


def _shape_mask(shape: str, X, Y, cx, cy, r: float) -> np.ndarray:
    """X (1,1,W), Y (1,H,1) pixel centres; cx, cy (T,1,1). Returns (T,H,W) bool."""
    if shape == "circle":
        return (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
    if shape == "square":
        return (np.abs(X - cx) <= r) & (np.abs(Y - cy) <= r)
    # triangle, apex up: half-width grows linearly from 0 at the top edge to r at the bottom edge
    return (np.abs(Y - cy) <= r) & (np.abs(X - cx) <= (Y - (cy - r)) / 2.0)


def render_video(truth: ClipTruth, cfg: DataConfig = DataConfig()):
    pos, col = trajectory(truth, cfg)
    n, T = pos.shape[:2]
    X = (np.arange(cfg.width) + 0.5)[None, None, :]
    Y = (np.arange(cfg.height) + 0.5)[None, :, None]
    video = np.zeros((T, cfg.height, cfg.width, 3), dtype=np.uint8)
    for i, o in enumerate(truth.prompt.objects):
        mask = _shape_mask(o.shape, X, Y, pos[i, :, 0][:, None, None], pos[i, :, 1][:, None, None], cfg.radius)
        video = np.where(mask[..., None], PALETTE[col[i]][:, None, None, :], video)
    return video, pos, col


def make_clip(split: str, index: int, n_chunks: int = 1, cfg: DataConfig = DataConfig(), base_seed: int = 0) -> Clip:
    """Deterministic clip for (split, index, n_chunks, base_seed)."""
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, SPLITS[split], index, n_chunks]))
    mode = {"train": "exclude", "val": "exclude", "test": "exclude", "test_comp": "include"}[split]
    truth = _sample_truth(rng, cfg, n_chunks, mode)
    video, pos, col = render_video(truth, cfg)
    return Clip(split, index, truth, render_caption(truth.prompt), video, pos, col)


# ----------------------------------------------------------------------------- dataset


class FuzzShapesDataset:
    """Map-style dataset (works with torch DataLoader; returns numpy, no torch import).

    Fixed n_chunks per dataset so default collation works; build one dataset per length.
    Items: video (T,H,W,3) uint8, tokens (L,) int64, caption, n_objects,
    positions (2,T,2) float32 (NaN-padded), colors (2,T) int64 (-1-padded).
    """

    def __init__(self, split: str, length: int, n_chunks: int = 1, cfg: DataConfig = DataConfig(), seed: int = 0):
        self.split, self.length, self.n_chunks, self.cfg, self.seed = split, length, n_chunks, cfg, seed
        self.vocab = Vocab()
        self.max_len = max_tokens(n_chunks)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < self.length:
            raise IndexError(i)
        clip = make_clip(self.split, i, self.n_chunks, self.cfg, self.seed)
        n, T = clip.positions.shape[:2]
        pos = np.full((2, T, 2), np.nan, dtype=np.float32)
        col = np.full((2, T), -1, dtype=np.int64)
        pos[:n], col[:n] = clip.positions, clip.colors
        return {
            "video": clip.video,
            "tokens": self.vocab.encode(clip.caption, self.max_len),
            "caption": clip.caption,
            "n_objects": n,
            "positions": pos,
            "colors": col,
        }
