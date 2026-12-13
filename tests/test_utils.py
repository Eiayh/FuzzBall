import json
import struct
import zlib

import numpy as np
import pytest

from fuzzball.utils import JsonlLogger, seed_everything, write_png


def test_seed_everything_reproducible():
    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    assert np.array_equal(a, np.random.rand(3))


def test_jsonl_logger(tmp_path):
    p = tmp_path / "sub" / "log.jsonl"
    lg = JsonlLogger(str(p))
    lg.log(1, loss_a=0.5, loss_b=2)
    lg.log(2, loss_a=0.25, loss_b=1)
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2] and rows[1]["loss_a"] == 0.25


def test_write_png_is_valid(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (5, 7, 3), dtype=np.uint8)
    p = tmp_path / "x.png"
    write_png(str(p), img)
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (7, 5)
    i = data.index(b"IDAT")
    n = struct.unpack(">I", data[i - 4 : i])[0]
    raw = zlib.decompress(data[i + 4 : i + 4 + n])
    rows = np.frombuffer(raw, np.uint8).reshape(5, 1 + 7 * 3)
    assert (rows[:, 0] == 0).all() and np.array_equal(rows[:, 1:].reshape(5, 7, 3), img)


def test_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from fuzzball.utils import load_checkpoint, save_checkpoint

    p = str(tmp_path / "ck.pt")
    save_checkpoint(p, {"w": torch.arange(4.0)}, seed=7, config={"a": 1})
    ck = load_checkpoint(p)
    assert torch.equal(ck["state"]["w"], torch.arange(4.0))
    assert ck["meta"]["seed"] == 7 and ck["meta"]["config"] == {"a": 1}
