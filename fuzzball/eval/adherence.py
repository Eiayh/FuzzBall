"""Per-attribute prompt adherence of a video, measured with the hand-written tracker.

Only *stated* attributes are checked. Unstated ones (initial colour or speed the
caption omits) are free, except that colour must not change without being asked
(a "colour persistence" check against the previous chunk's observed colour).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..config import DataConfig
from ..data.grammar import COLOR_NAMES, DIRECTIONS, SHAPES, SPEED_NAMES, ClipPrompt
from .trackers import Tracks, TrackerConfig, track_video


@dataclass(frozen=True)
class Check:
    obj: int  # prompt object index
    attr: str  # "shape" | "color" | "motion" | "speed"
    chunk: int  # chunk index, or -1 for whole-clip attributes
    ok: bool


@dataclass
class AdherenceResult:
    checks: list[Check]

    def rate(self, attr: str | None = None, chunk: int | None = None) -> float:
        sel = [c for c in self.checks if (attr is None or c.attr == attr) and (chunk is None or c.chunk == chunk)]
        return float("nan") if not sel else sum(c.ok for c in sel) / len(sel)

    @property
    def all_ok(self) -> bool:
        return all(c.ok for c in self.checks)


def _mode(x: np.ndarray) -> int:
    x = x[x >= 0]
    return -1 if x.size == 0 else int(np.bincount(x).argmax())


def chunk_color(tr: Tracks, i: int, k: int, F: int) -> int:
    return _mode(tr.color[i, k * F : (k + 1) * F])


def chunk_velocity(tr: Tracks, i: int, k: int, F: int) -> np.ndarray | None:
    """Mean per-frame velocity (vx, vy) over chunk k, or None if <2 valid frames."""
    p = tr.pos[i, k * F : (k + 1) * F]
    ok = np.where(~np.isnan(p[:, 0]))[0]
    if len(ok) < 2:
        return None
    return (p[ok[-1]] - p[ok[0]]) / (ok[-1] - ok[0])


def chunk_motion(v: np.ndarray | None, cfg: TrackerConfig) -> str | None | bool:
    """Direction name, None for still, or False if unmeasurable."""
    if v is None:
        return False
    if np.hypot(*v) < cfg.still_speed:
        return None
    if abs(v[0]) >= abs(v[1]):
        return "right" if v[0] > 0 else "left"
    return "down" if v[1] > 0 else "up"


def speed_class(speed_px: float, dcfg: DataConfig) -> str:
    return min(dcfg.speeds, key=lambda kv: abs(kv[1] - speed_px))[0]


def _match(tr: Tracks, prompt: ClipPrompt, F: int) -> list[int]:
    """prompt object i -> track index, by shape (and stated colour) observed in the clip."""
    n = len(prompt.objects)
    obs_shape = [_mode(tr.shape[j]) for j in range(n)]
    obs_color0 = [chunk_color(tr, j, 0, F) for j in range(n)]
    best, best_cost = list(range(n)), np.inf
    for perm in itertools.permutations(range(n)):
        cost = 0
        for i, o in enumerate(prompt.objects):
            j = perm[i]
            cost += 2 * (obs_shape[j] != SHAPES.index(o.shape))
            if o.color is not None:
                cost += obs_color0[j] != COLOR_NAMES.index(o.color)
        if cost < best_cost:
            best, best_cost = list(perm), cost
    return best


def adherence(
    video: np.ndarray,
    prompt: ClipPrompt,
    dcfg: DataConfig = DataConfig(),
    tcfg: TrackerConfig = TrackerConfig(),
) -> AdherenceResult:
    F, n_chunks, n = dcfg.chunk_frames, prompt.n_chunks, len(prompt.objects)
    tr = track_video(video, n, tcfg)
    perm = _match(tr, prompt, F)
    checks: list[Check] = []
    for i, o in enumerate(prompt.objects):
        j = perm[i]
        checks.append(Check(i, "shape", -1, _mode(tr.shape[j]) == SHAPES.index(o.shape)))

        prev = None
        vels = []
        for k, ev in enumerate(o.events):
            col = chunk_color(tr, j, k, F)
            if ev.recolor is not None:
                expect = COLOR_NAMES.index(ev.recolor)
            elif k == 0:
                expect = COLOR_NAMES.index(o.color) if o.color else None
            else:
                expect = prev  # no change requested: colour must persist
            if expect is not None:
                checks.append(Check(i, "color", k, col == expect and col >= 0))
            prev = col

            v = chunk_velocity(tr, j, k, F)
            m = chunk_motion(v, tcfg)
            checks.append(Check(i, "motion", k, m is not False and m == ev.move))
            if ev.move is not None and v is not None:
                vels.append(float(np.hypot(*v)))

        if o.speed is not None:
            ok = bool(vels) and speed_class(float(np.median(vels)), dcfg) == o.speed
            checks.append(Check(i, "speed", -1, ok))
    return AdherenceResult(checks)


def adherence_summary(videos, prompts, dcfg: DataConfig = DataConfig(), tcfg: TrackerConfig = TrackerConfig()) -> dict:
    """Per-attribute and overall adherence over many (video, prompt) pairs.

    Returns {"overall": r, "shape": r, "color": r, "motion": r, "speed": r, "n_checks": n, "by_chunk": {k: r}}.
    """
    tally: dict[str, list[int]] = {}
    by_chunk: dict[int, list[int]] = {}
    for vid, pr in zip(videos, prompts):
        for c in adherence(vid, pr, dcfg, tcfg).checks:
            for key in (c.attr, "overall"):
                t = tally.setdefault(key, [0, 0])
                t[0] += c.ok
                t[1] += 1
            if c.chunk >= 0:
                t = by_chunk.setdefault(c.chunk, [0, 0])
                t[0] += c.ok
                t[1] += 1
    out = {k: v[0] / v[1] for k, v in tally.items()}
    out["n_checks"] = tally.get("overall", [0, 0])[1]
    out["by_chunk"] = {k: v[0] / v[1] for k, v in sorted(by_chunk.items())}
    return out
