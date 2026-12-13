"""Word-level vocabulary built from the grammar (so it cannot drift from it)."""
from __future__ import annotations

import re

import numpy as np

from .grammar import COLOR_NAMES, DIRECTIONS, SHAPES, SPEED_WORDS

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)
WORDS = (
    ("a", "stays", "still", "moves", "then", "turns", "and", ",", ".")
    + COLOR_NAMES
    + SHAPES
    + DIRECTIONS
    + tuple(SPEED_WORDS.values())
)


def tokenize(caption: str) -> list[str]:
    return re.findall(r"[a-z]+|[,.]", caption.lower())


def max_tokens(n_chunks: int, n_objects: int = 2) -> int:
    """Tight upper bound on encoded length (incl. BOS/EOS).

    Per object the worst case is 7 tokens per chunk: the speed adverb appears at most
    once, so e.g. 'a magenta triangle moves right quickly .' (7) followed by
    ', then turns magenta and moves right' (7) repeated.
    """
    return n_objects * 7 * n_chunks + 2


class Vocab:
    def __init__(self) -> None:
        self.itos = list(SPECIALS) + list(WORDS)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.stoi[s] for s in SPECIALS)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, caption: str, max_len: int | None = None) -> np.ndarray:
        ids = [self.bos_id] + [self.stoi.get(t, self.unk_id) for t in tokenize(caption)] + [self.eos_id]
        if max_len is not None:
            if len(ids) > max_len:
                raise ValueError(f"caption needs {len(ids)} tokens, max_len={max_len}")
            ids = ids + [self.pad_id] * (max_len - len(ids))
        return np.asarray(ids, dtype=np.int64)

    def decode(self, ids) -> str:
        words = [self.itos[int(i)] for i in ids if int(i) not in (self.pad_id, self.bos_id, self.eos_id)]
        return " ".join(words)
