import numpy as np

from fuzzball.config import DataConfig
from fuzzball.data.fuzzshapes import (
    HELDOUT_COMBOS,
    FuzzShapesDataset,
    make_clip,
    realized_colors,
    uses_heldout,
)

CFG = DataConfig()


def test_deterministic_and_distinct():
    a, b = make_clip("train", 7, 2), make_clip("train", 7, 2)
    assert a.caption == b.caption and np.array_equal(a.video, b.video)
    assert not np.array_equal(a.video, make_clip("train", 8, 2).video)
    assert not np.array_equal(a.video, make_clip("val", 7, 2).video)
    assert not np.array_equal(a.video, make_clip("train", 7, 2, base_seed=1).video)


def test_shapes_dtypes_and_length():
    for n in (1, 2, 3):
        c = make_clip("train", 0, n)
        assert c.video.shape == (n * CFG.chunk_frames, CFG.height, CFG.width, 3) and c.video.dtype == np.uint8
        assert c.positions.shape[1] == n * CFG.chunk_frames == c.colors.shape[1]


def test_objects_stay_inside_canvas_and_apart():
    for n in (1, 3, 6):
        for i in range(150):
            c = make_clip("train", i, n)
            r = CFG.radius
            assert c.positions.min() >= r and c.positions.max() <= CFG.width - r
            if len(c.positions) == 2:
                gap = np.abs(c.positions[0] - c.positions[1]).max(axis=1) - 2 * r
                assert gap.min() >= CFG.min_gap - 1e-9


def test_colours_distinct_at_all_times_and_recolor_changes_colour():
    for i in range(300):
        c = make_clip("train", i, 3)
        rc = realized_colors(c.truth)
        if len(rc) == 2:
            assert all(x != y for x, y in zip(*rc))
        for o, row in zip(c.truth.prompt.objects, rc):
            for k, ev in enumerate(o.events):
                if ev.recolor:
                    assert row[k] == ev.recolor and row[k] != row[k - 1]


def test_stated_attributes_match_truth_and_unstated_exist():
    unstated_color = unstated_speed = stated_speed = 0
    for i in range(400):
        c = make_clip("train", i, 2)
        for j, o in enumerate(c.truth.prompt.objects):
            if o.color:
                assert o.color == c.truth.colors0[j]
            else:
                unstated_color += 1
            if o.speed:
                assert o.speed == c.truth.speeds[j]
                stated_speed += 1
            elif any(e.move for e in o.events):
                unstated_speed += 1
    assert unstated_color > 0 and unstated_speed > 0 and stated_speed > 0  # multimodal cases exist


def test_heldout_split_logic():
    for i in range(300):
        for s in ("train", "val", "test"):
            c = make_clip(s, i, 3)
            assert not uses_heldout(c.truth)
        c = make_clip("test_comp", i, 2)
        assert uses_heldout(c.truth)
    assert len(HELDOUT_COMBOS) == 3


def test_rendered_pixels_use_only_palette_and_background():
    c = make_clip("train", 3, 2)
    px = c.video.reshape(-1, 3)
    uniq = {tuple(p) for p in np.unique(px, axis=0)}
    assert (0, 0, 0) in uniq and len(uniq) <= 1 + 6


def test_long_clips_sample_and_all_objects_move_sometimes():
    moved = 0
    for i in range(100):
        c = make_clip("test", i, 6)
        assert c.video.shape[0] == 96
        moved += any(e.move for o in c.truth.prompt.objects for e in o.events)
    assert moved > 50  # the on-canvas rejection must not collapse long clips to "everything still"


def test_dataset_items():
    ds = FuzzShapesDataset("train", length=5, n_chunks=2)
    it = ds[0]
    assert len(ds) == 5 and it["video"].shape[0] == 32
    assert it["tokens"].shape == (ds.max_len,) and it["tokens"].dtype == np.int64
    assert it["positions"].shape == (2, 32, 2) and it["colors"].shape == (2, 32)
    assert it["n_objects"] in (1, 2)
    if it["n_objects"] == 1:
        assert np.isnan(it["positions"][1]).all() and (it["colors"][1] == -1).all()
