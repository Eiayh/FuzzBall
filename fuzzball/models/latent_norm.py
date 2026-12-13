"""Per-channel latent normalisation (stats are computed once by train_vae and stored in vae_final.pt)."""
from __future__ import annotations

import torch


class LatentNorm:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, device=None):
        self.mean = mean.reshape(1, -1, 1, 1, 1).float()
        self.std = std.reshape(1, -1, 1, 1, 1).float().clamp(min=1e-3)
        if device is not None:
            self.to(device)

    def to(self, device):
        self.mean, self.std = self.mean.to(device), self.std.to(device)
        return self

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean) / self.std

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean

    @classmethod
    def identity(cls, channels: int) -> "LatentNorm":
        return cls(torch.zeros(channels), torch.ones(channels))
