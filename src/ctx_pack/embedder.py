"""Deterministic L2-normalized dense character-n-gram + word vector embedder (zero API keys)."""

from __future__ import annotations

import hashlib
import math
import re

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    idx = raw % dim
    sign = 1.0 if ((raw >> 17) & 1) == 0 else -1.0
    return idx, sign


def embed_text(text: str, *, dim: int = 256) -> list[float]:
    """Build an L2-normalized dense vector capturing subword char 3/4-grams and normalized words."""
    vec = [0.0] * dim
    lowered = text.lower()
    words = _WORD_RE.findall(lowered)
    if not words:
        return vec

    for w in words:
        idx, sign = _hash_bucket(f"w:{w}", dim)
        vec[idx] += sign * 1.4
        padded = f"<{w}>"
        for n in (3, 4):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    g = padded[i : i + n]
                    g_idx, g_sign = _hash_bucket(f"c{n}:{g}", dim)
                    vec[g_idx] += g_sign * 0.55

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match.")
    return sum(x * y for x, y in zip(a, b, strict=False))
