import numpy as np
import pytest

from fuzzball.config import DataConfig
from fuzzball.data.fuzzshapes import _shape_mask, make_clip
from fuzzball.data.grammar import SHAPES
from fuzzball.eval.adherence import adherence
from fuzzball.eval.trackers import classify_shape, detect, track_video

CFG = DataConfig()


def test_shape_classification_across_subpixel_positions():
    X = (np.arange(64) + 0.5)[None, None, :]
    Y = (np.arange(64) + 0.5)[None, :, None]
    rng = np.random.default_rng(0)
    cx, cy = rng.uniform(8, 56, 500), rng.uniform(8, 56, 500)
    for s in SHAPES:
        m = _shape_mask(s, X, Y, cx[:, None, None], cy[:, None, None], CFG.radius)
        for k in range(500):
            frame = np.where(m[k][..., None], np.array([255, 0, 0], np.uint8), np.uint8(0))
            (d,) = detect(frame)
            assert d.shape == SHAPES.index(s), (s, d.fill)


def test_ground_truth_clips_score_perfectly():
    """M0 gate: trackers recover colour/shape/motion/speed on clean clips (>=99%; expected 100%)."""
    ok = tot = 0
    for split in ("train", "test_comp"):
        for n in (1, 2, 3, 6):
            for i in range(80):
                c = make_clip(split, i, n)
                r = adherence(c.video, c.truth.prompt)
                ok += sum(x.ok for x in r.checks)
                tot += len(r.checks)
    assert ok / tot >= 0.99, ok / tot


def test_tracked_displacement_matches_ground_truth():
    for i in range(60):
        c = make_clip("train", i, 3)
        tr = track_video(c.video, len(c.positions))
        # match tracks to objects by nearest first-frame centre
        for g in c.positions:
            j = np.argmin([np.hypot(*(tr.pos[k, 0] - g[0])) for k in range(len(tr.pos))])
            d_tr = tr.pos[j] - tr.pos[j, 0]
            d_gt = g - g[0]
            # Binary rasterisation snaps the centroid to whole-pixel steps, so the error is
            # bounded by ~1 px. Over a 15-step chunk that is <0.07 px/frame of velocity error,
            # far below the 0.375 px/frame gap between speed classes.
            assert np.nanmax(np.abs(d_tr - d_gt)) < 1.0


def test_adherence_discriminates_wrong_prompts():
    """The checker must not be vacuous: a video scored against another clip's prompt should fail often."""
    same, diff = [], []
    for i in range(120):
        a, b = make_clip("train", i, 2), make_clip("train", i + 1000, 2)
        same.append(adherence(a.video, a.truth.prompt).all_ok)
        diff.append(adherence(a.video, b.truth.prompt).all_ok)
    assert np.mean(same) == 1.0
    assert np.mean(diff) < 0.35


def test_robust_to_mild_noise():
    rng = np.random.default_rng(0)
    ok = tot = 0
    for i in range(60):
        c = make_clip("train", i, 2)
        noisy = np.clip(c.video / 255.0 + rng.normal(0, 0.05, c.video.shape), 0, 1).astype(np.float32)
        r = adherence(noisy, c.truth.prompt)
        ok += sum(x.ok for x in r.checks)
        tot += len(r.checks)
    assert ok / tot >= 0.95, ok / tot


def test_missing_objects_fail_instead_of_crashing():
    c = make_clip("train", 0, 2)
    blank = np.zeros_like(c.video)
    r = adherence(blank, c.truth.prompt)
    assert not r.all_ok and r.rate("shape") == 0.0


@pytest.mark.parametrize("fill,expected", [(0.5, "triangle"), (0.8, "circle"), (1.0, "square")])
def test_classify_shape_thresholds(fill, expected):
    assert SHAPES[classify_shape(fill)] == expected
