import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fuzzball.config import GenTrainConfig, GeneratorConfig, VAEConfig  # noqa: E402
from fuzzball.data.vocab import Vocab  # noqa: E402
from fuzzball.models.generator import ChunkGenerator, flow_matching_loss, sample_euler  # noqa: E402
from fuzzball.models.latent_norm import LatentNorm  # noqa: E402
from fuzzball.models.vae import VideoVAE, n_params  # noqa: E402
from fuzzball.sample import generate_chunks, null_ids  # noqa: E402
from fuzzball.train.train_gen import ema_update, lr_at  # noqa: E402
from fuzzball.utils import save_checkpoint  # noqa: E402

V = Vocab()
TINY = GeneratorConfig(latent_shape=(4, 4, 8, 8), dim=64, depth=2, heads=4, text_layers=1, vocab_size=len(V))


def ids(*captions, L=16):
    return torch.stack([torch.as_tensor(V.encode(c, L)) for c in captions])


def test_default_size_and_shapes():
    m = ChunkGenerator(dataclasses.replace(GeneratorConfig(), vocab_size=len(V)))
    assert 5e6 < n_params(m) < 30e6
    x = torch.randn(2, 8, 4, 16, 16)
    out = m(x, torch.rand(2), ids("a red circle moves right .", "a square stays still ."))
    assert out.shape == x.shape


def test_untrained_output_is_zero_by_construction():
    """adaLN-Zero + zero-init head: the untrained network predicts v = 0, so the loss is E|x1-x0|^2 ~ 2."""
    m = ChunkGenerator(TINY)
    x = torch.randn(4, 4, 4, 8, 8)
    assert m(x, torch.rand(4), ids("a circle stays still .").expand(4, -1)).abs().max() == 0
    loss, _ = flow_matching_loss(m, torch.randn(256, 4, 4, 8, 8) * 0 + torch.randn(256, 4, 4, 8, 8), ids("a").expand(256, -1))
    assert 1.5 < loss.item() < 2.6


class _Oracle(torch.nn.Module):
    """Perfect velocity field for a point-mass data distribution at c."""

    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x, t, text_ids):
        t = t.view(-1, 1, 1, 1, 1).clamp(max=1 - 1e-4)
        x0 = (x - t * self.c) / (1 - t)
        return self.c - x0


def test_flow_matching_loss_zero_for_oracle_and_euler_lands_on_data():
    c = torch.full((1, 4, 4, 8, 8), 0.7)
    m = _Oracle(c)
    x1 = c.expand(8, -1, -1, -1, -1)
    loss, _ = flow_matching_loss(m, x1, ids("a").expand(8, -1))
    assert loss.item() < 1e-6
    out = sample_euler(m, ids("a").expand(3, -1), steps=7, latent_shape=(4, 4, 8, 8))
    assert torch.allclose(out, c.expand(3, -1, -1, -1, -1), atol=1e-3)


class _CondModel(torch.nn.Module):
    """v = 1 for any real caption, 0 for the empty caption."""

    def forward(self, x, t, text_ids):
        real = (text_ids != 0).sum(1) > 2  # empty caption is just BOS EOS
        return real.float().view(-1, 1, 1, 1, 1).expand_as(x)


def test_classifier_free_guidance_extrapolates():
    V_ = V
    cap, null = ids("a red circle moves right ."), null_ids(V_, 16, "cpu")
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    x_start = torch.randn(1, 2, 2, 2, 2, generator=g1)
    out = sample_euler(_CondModel(), cap, steps=5, cfg_scale=3.0, null_ids=null, generator=g2, latent_shape=(2, 2, 2, 2))
    assert torch.allclose(out - x_start, torch.full_like(out, 3.0), atol=1e-5)  # v_u + 3 (v_c - v_u) = 3
    plain = sample_euler(_CondModel(), cap, steps=5, generator=torch.Generator().manual_seed(0), latent_shape=(2, 2, 2, 2))
    assert torch.allclose(plain - x_start, torch.full_like(out, 1.0), atol=1e-5)


def test_caption_dropout_uses_null_ids():
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x, t, text_ids):
            seen.append(text_ids.clone())
            return torch.zeros_like(x)

    n = null_ids(V, 16, "cpu")
    flow_matching_loss(Spy(), torch.randn(64, 2, 2, 2, 2), ids("a red circle moves right .").expand(64, -1), null_ids=n, p_uncond=0.5)
    dropped = (seen[0] == n).all(1).float().mean().item()
    assert 0.25 < dropped < 0.75
    seen.clear()
    flow_matching_loss(Spy(), torch.randn(16, 2, 2, 2, 2), ids("a red circle moves right .").expand(16, -1), null_ids=n, p_uncond=0.0)
    assert not (seen[0] == n).all(1).any()


def test_model_actually_uses_the_caption():
    """Overfit two (caption -> latent) pairs; samples must land nearer their own target than the other."""
    torch.manual_seed(0)
    m = ChunkGenerator(TINY)
    caps = ids("a red circle moves right .", "a blue square stays still .")
    targets = torch.randn(2, 4, 4, 8, 8)
    opt = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(250):
        idx = torch.randint(0, 2, (16,))
        loss, _ = flow_matching_loss(m, targets[idx], caps[idx], t_logit_std=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    out = sample_euler(m, caps, steps=20, generator=torch.Generator().manual_seed(1))
    d = torch.cdist(out.flatten(1), targets.flatten(1))
    assert d[0, 0] < d[0, 1] and d[1, 1] < d[1, 0]
    assert d[0, 0] < 0.5 * targets.flatten(1).norm(dim=1).mean()


def test_ema_and_lr_schedule():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = [p.clone() for p in a.parameters()]
    ema_update(a, b, 0.9)
    for pa, p0, pb in zip(a.parameters(), before, b.parameters()):
        assert torch.allclose(pa, 0.9 * p0 + 0.1 * pb, atol=1e-6)
    tc = GenTrainConfig(steps=1000, warmup=100, lr=1e-3, min_lr_frac=0.1)
    assert lr_at(0, tc) < lr_at(99, tc) and lr_at(1000, tc) == pytest.approx(1e-4, rel=1e-3)


def test_latent_norm_roundtrip():
    z = torch.randn(2, 3, 4, 5, 5) * 3 + 2
    ln = LatentNorm(z.mean(dim=(0, 2, 3, 4)), z.std(dim=(0, 2, 3, 4)))
    n = ln.normalize(z)
    assert n.mean().abs() < 1e-5 and (n.std() - 1).abs() < 0.05
    assert torch.allclose(ln.denormalize(n), z, atol=1e-5)


def _tiny_vae_ckpt(path):
    vc = VAEConfig(stem_channels=8, channels=(16, 16), latent_channels=4, groups=4)
    vae = VideoVAE(vc)
    stats = {"mean": torch.zeros(4), "std": torch.ones(4)}
    save_checkpoint(str(path), {"model": vae.state_dict(), "step": 0, "latent_stats": stats},
                    config={"vae": dataclasses.asdict(vc)})
    return vc


def test_generate_chunks_is_seeded_and_decodes_to_frames(tmp_path):
    from fuzzball.sample import load_vae

    _tiny_vae_ckpt(tmp_path / "vae.pt")
    vae, _, ln = load_vae(str(tmp_path / "vae.pt"), "cpu")
    gen = ChunkGenerator(dataclasses.replace(TINY, latent_shape=(4, 4, 16, 16), dim=32, depth=1, heads=2)).eval()
    caps = ["a red circle moves right .", "a square stays still ."]
    a = generate_chunks(gen, vae, ln, V, caps, steps=2, seed=3)
    b = generate_chunks(gen, vae, ln, V, caps, steps=2, seed=3)
    c = generate_chunks(gen, vae, ln, V, caps, steps=2, seed=4)
    assert a.shape == (2, 16, 64, 64, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_train_and_gate_scripts_run_end_to_end_on_cpu(tmp_path):
    """Smoke test of the whole M2 pipeline with tiny models: train, resume, then run the gate."""
    from fuzzball.eval.gate_m2 import main as gate
    from fuzzball.train.train_gen import main as train

    _tiny_vae_ckpt(tmp_path / "vae.pt")
    args = ["--vae-ckpt", str(tmp_path / "vae.pt"), "--out", str(tmp_path / "gen"), "--steps", "4", "--batch-size", "2",
            "--num-workers", "0", "--log-every", "2", "--eval-every", "2", "--ckpt-every", "2", "--gen-dim", "32",
            "--gen-depth", "1", "--val-n", "3", "--eval-steps", "2", "--device", "cpu"]
    train(args)
    assert (tmp_path / "gen" / "gen_final.pt").exists() and (tmp_path / "gen" / "log.jsonl").exists()
    rows = [__import__("json").loads(line) for line in (tmp_path / "gen" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [2, 4] and "fm_loss" in rows[0] and "val_adh_cfg1" in rows[0]
    train(args)  # resume from the finished run: must not crash or retrain
    code = gate(["--vae-ckpt", str(tmp_path / "vae.pt"), "--gen-ckpt", str(tmp_path / "gen" / "gen_final.pt"), "--n", "4",
                 "--steps", "2", "--cfg-scales", "1.0", "2.0", "--diversity-prompts", "2", "--diversity-samples", "2",
                 "--device", "cpu", "--out-json", str(tmp_path / "g.json"), "--grid", str(tmp_path / "g.png")])
    assert code == 1  # an untrained tiny model must FAIL the gate
    assert (tmp_path / "g.json").exists() and (tmp_path / "g.png").exists()


def test_caption_padding_does_not_change_output():
    torch.manual_seed(0)
    m = ChunkGenerator(TINY).eval()
    for p in list(m.proj.parameters()) + list(m.ada_f[1].parameters()) + [q for b in m.blocks for q in b.ada[1].parameters()]:
        torch.nn.init.normal_(p, std=0.1)  # undo the zero-init so the output depends on the text
    x, t = torch.randn(2, 4, 4, 8, 8), torch.rand(2)
    cap = "a green triangle moves up slowly ."
    a = m(x, t, ids(cap, cap, L=16))
    b = m(x, t, ids(cap, cap, L=40))
    assert a.abs().max() > 0 and torch.allclose(a, b, atol=1e-4)
    other = m(x, t, ids("a red circle stays still .", "a red circle stays still .", L=16))
    assert not torch.allclose(a, other, atol=1e-3)  # and different captions do change it
