"""Tiny from-scratch text encoder (spec component A): word embeddings + a 2-layer transformer."""
from __future__ import annotations

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, heads: int, layers: int, max_len: int, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)

    def forward(self, ids: torch.Tensor):
        """ids (B,L) -> (tokens (B,L,D), pad_mask (B,L) True where padded)."""
        pad = ids == self.pad_id
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        return self.enc(x, src_key_padding_mask=pad), pad
