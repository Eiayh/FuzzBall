import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fuzzball.config import VAEConfig, VAETrainConfig  # noqa: E402
from fuzzball.eval.recon_metrics import foreground_mask, psnr, seam_ratio, ssim  # noqa: E402
from fuzzball.models.vae import VideoVAE, n_params, tensor_to_video, video_to_tensor  # noqa: E402
from fuzzball.train.train_vae import lr_at, to_chunks, vae_loss  # noqa: E402

SMALL = VAEConfig(stem_channels=8, channels=(16, 16), latent_channels=4, groups=4)


def test_shapes_and_compression():
    m = VideoVAE().eval()
    assert 2e6 < n_params(m) < 8e6
    x = torch.rand(2, 3, 16, 64, 64)
    y, mean, logvar = m(x, sample=False)
    assert y.shape == x.shape
    assert mean.shape == logvar.shape == (2, 8, 4, 16, 16)  # x4 time, x4 space


def test_eval_is_deterministic_and_sampling_is_not():
    m = VideoVAE(SMALL).eval()
    x = torch.rand(1, 3, 16, 64, 64)
    assert torch.equal(m(x, sample=False)[0], m(x, sample=False)[0])
    assert not torch.equal(m(x, sample=True)[0], m(x, sample=True)[0])


def test_chunks_are_independent():
    """A chunk's latent must not depend on its neighbours (needed for chunk-autoregression)."""
    m = VideoVAE(SMALL).eval()
    v = torch.rand(1, 3, 48, 64, 64)
    z_all = m.encode_video(v)
    z_mid = m.encode_video(v[:, :, 16:32])
    assert z_all.shape == (1, 3, 4, 4, 16, 16)
    assert torch.allclose(z_all[:, 1], z_mid[:, 0], atol=1e-5)
    other = v.clone()
    other[:, :, 32:] = torch.rand_like(other[:, :, 32:])
    assert torch.allclose(m.encode_video(other)[:, :2], z_all[:, :2], atol=1e-5)


def test_decode_video_roundtrip_shape_and_range():
    m = VideoVAE(SMALL).eval()
    v = torch.rand(2, 3, 32, 64, 64)
    out = m.decode_video(m.encode_video(v))
    assert out.shape == v.shape and out.min() >= 0 and out.max() <= 1


def test_tensor_conversions_roundtrip():
    v = np.random.default_rng(0).integers(0, 256, (2, 16, 64, 64, 3), dtype=np.uint8)
    assert np.array_equal(tensor_to_video(video_to_tensor(v)), v)


def test_to_chunks_ordering():
    v = torch.arange(2 * 3 * 32).float().reshape(2, 3, 32, 1, 1).expand(2, 3, 32, 4, 4).contiguous()
    c = to_chunks(v, 16)
    assert c.shape == (4, 3, 16, 4, 4)
    assert torch.equal(c[1], v[0, :, 16:32]) and torch.equal(c[2], v[1, :, :16])


def test_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    from fuzzball.data.fuzzshapes import make_clip

    v = video_to_tensor(np.stack([make_clip("train", i, 1).video for i in range(2)]))
    m = VideoVAE(SMALL)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    tc = VAETrainConfig(kl_weight=1e-6)
    first = last = None
    for i in range(40):
        recon, mean, logvar = m(v)
        loss, parts = vae_loss(v, recon, mean, logvar, tc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or parts["total"]
        last = parts["total"]
    assert last < 0.6 * first


def test_loss_terms_and_foreground_weighting():
    x = torch.zeros(1, 3, 4, 8, 8)
    x[:, :, :, :2, :2] = 1.0
    bad_on_fg, bad_on_bg = x.clone(), x.clone()
    bad_on_fg[:, :, :, :2, :2] = 0.0
    bad_on_bg[:, :, :, 4:6, 4:6] = 1.0
    zero = torch.zeros(1, 1, 1, 1, 1)
    tc = VAETrainConfig(kl_weight=0.0, mse_weight=0.0, fg_weight=4.0)
    l_fg = vae_loss(x, bad_on_fg, zero, zero, tc)[1]["l1_fg"]
    l_bg = vae_loss(x, bad_on_bg, zero, zero, tc)[1]["l1_fg"]
    assert l_fg == pytest.approx(5.0 * l_bg)  # same number of wrong pixels, 5x weight on foreground
    assert set(vae_loss(x, x, zero, zero, tc)[1]) == {"l1_fg", "mse", "kl", "total"}


def test_lr_schedule():
    tc = VAETrainConfig(steps=1000, warmup=100, lr=1e-3, min_lr_frac=0.1)
    assert lr_at(0, tc) < lr_at(99, tc) <= 1e-3
    assert lr_at(100, tc) == pytest.approx(1e-3, rel=1e-3)
    assert lr_at(1000, tc) == pytest.approx(1e-4, rel=1e-3)


def test_metrics_known_values():
    x = torch.rand(2, 3, 4, 16, 16)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-5)
    y = (x + 0.1).clamp(0, 1)
    assert psnr(x, x).min() > 90
    assert psnr(torch.zeros(1, 3, 2, 4, 4), torch.full((1, 3, 2, 4, 4), 0.1)).item() == pytest.approx(20.0, abs=1e-3)
    assert ssim(y, x).max() < 1.0
    blank = torch.zeros(1, 3, 1, 16, 16)
    assert foreground_mask(blank).sum() == 0
    dot = blank.clone()
    dot[:, :, :, 8, 8] = 1.0
    m = foreground_mask(dot, dilate=3)[0, 0, 0]
    assert m[8, 8] == 1 and m[5:12, 5:12].sum() == 49 and m.sum() == 49  # exactly the 7x7 neighbourhood


def test_seam_ratio_detects_boundary_errors():
    g = torch.zeros(1, 3, 32, 8, 8)
    r = g.clone()
    assert seam_ratio(r, g) == pytest.approx(0.0, abs=1e-6)  # perfect reconstruction: no seam error at all
    r[:, :, 16:] += 0.2  # a jump exactly at the chunk boundary (frame 15 -> 16)
    g2 = g.clone()
    g2 += torch.randn_like(g2) * 0.001
    assert seam_ratio(r, g2) > 10
    assert np.isnan(seam_ratio(g[:, :, :16], g[:, :, :16]))
