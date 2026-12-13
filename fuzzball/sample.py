"""Inference helpers: captions -> generated chunk -> decoded frames."""
from __future__ import annotations

import numpy as np
import torch

from .config import GeneratorConfig, VAEConfig
from .data.vocab import Vocab
from .models.generator import ChunkGenerator
from .utils import load_checkpoint
from .models.generator import sample_euler
from .models.latent_norm import LatentNorm
from .models.vae import VideoVAE, tensor_to_video


def encode_captions(vocab: Vocab, captions: list[str], device) -> torch.Tensor:
    L = max(len(vocab.encode(c)) for c in captions)
    return torch.stack([torch.as_tensor(vocab.encode(c, L)) for c in captions]).to(device)


def null_ids(vocab: Vocab, length: int, device) -> torch.Tensor:
    """The empty caption (BOS EOS PAD...), used as the unconditional input for guidance."""
    return torch.as_tensor(vocab.encode("", length))[None].to(device)


@torch.no_grad()
def generate_chunks(gen, vae: VideoVAE, lnorm: LatentNorm, vocab: Vocab, captions: list[str], *, steps: int = 20,
                    cfg_scale: float = 1.0, seed: int = 0, batch_size: int = 32) -> np.ndarray:
    """Generate one chunk per caption. Returns (N, 16, H, W, 3) uint8. Same seed -> same output."""
    device = next(gen.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for b in range(0, len(captions), batch_size):
        ids = encode_captions(vocab, captions[b : b + batch_size], device)
        z = sample_euler(gen, ids, steps=steps, cfg_scale=cfg_scale, generator=g,
                         null_ids=null_ids(vocab, ids.shape[1], device) if cfg_scale != 1.0 else None)
        z = lnorm.denormalize(z)
        out.append(tensor_to_video(vae.decode_video(z[:, None])))  # add the chunk axis
    return np.concatenate(out)


def load_vae(path: str, device):
    """-> (frozen VAE, VAEConfig, LatentNorm) from a vae_final.pt."""
    ck = load_checkpoint(path, map_location=str(device))
    vc = VAEConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["meta"]["config"]["vae"].items()})
    vae = VideoVAE(vc).to(device).eval().requires_grad_(False)
    vae.load_state_dict(ck["state"]["model"])
    st = ck["state"]["latent_stats"]
    return vae, vc, LatentNorm(st["mean"], st["std"], device)


def load_generator(path: str, device):
    """-> (EMA generator in eval mode, GeneratorConfig, step) from a gen_final.pt."""
    ck = load_checkpoint(path, map_location=str(device))
    d = {k: tuple(v) if isinstance(v, list) else v for k, v in ck["state"]["gen_cfg"].items()}
    gc = GeneratorConfig(**d)
    gen = ChunkGenerator(gc).to(device).eval().requires_grad_(False)
    gen.load_state_dict(ck["state"]["ema"])
    return gen, gc, ck["state"]["step"]
