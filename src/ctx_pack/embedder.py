"""Pluggable vector embedders for ctx-pack: deterministic offline default plus optional neural backends."""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from typing import Protocol, runtime_checkable

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    idx = raw % dim
    sign = 1.0 if ((raw >> 17) & 1) == 0 else -1.0
    return idx, sign


def _l2_normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 1e-12:
        return values
    return [v / norm for v in values]


def embed_text(text: str, *, dim: int = 256) -> list[float]:
    """Build an L2-normalized dense vector capturing subword char 3/4-grams and normalized words."""
    vec = [0.0] * dim
    words = _WORD_RE.findall(text.lower())
    if not words:
        return vec

    for word in words:
        idx, sign = _hash_bucket(f"w:{word}", dim)
        vec[idx] += sign * 1.4
        padded = f"<{word}>"
        for n in (3, 4):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    g_idx, g_sign = _hash_bucket(f"c{n}:{gram}", dim)
                    vec[g_idx] += g_sign * 0.55

    return _l2_normalize(vec)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match.")
    return sum(x * y for x, y in zip(a, b, strict=False))


@runtime_checkable
class Embedder(Protocol):
    """Minimal dense vector contract so offline hashed and neural backends swap cleanly."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...


class HashedSubwordEmbedder:
    """Zero-download, deterministic char-n-gram + word vector embedder used as offline CI default."""

    def __init__(self, *, dim: int = 512) -> None:
        if dim < 16:
            raise ValueError("Embedding dimension must be at least 16.")
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashed-subword-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        return embed_text(text, dim=self._dim)


class FastEmbedder:
    """Optional local ONNX neural embedder backed by fastembed (install via `uv sync --extra neural`)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            module = importlib.import_module("fastembed")
        except ImportError as exc:
            raise ImportError(
                "FastEmbedder requires optional dependency 'fastembed'. Install with: uv sync --extra neural"
            ) from exc
        self._model_name = model_name
        self._model = module.TextEmbedding(model_name=model_name)
        probe = list(next(iter(self._model.embed(["dimension probe"]))))
        self._dim = len(probe)

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = [float(x) for x in next(iter(self._model.embed([text])))]
        return _l2_normalize(vec)


class GeminiEmbedder:
    """Optional remote neural embedder backed by google-genai (install via `uv sync --extra gemini`)."""

    def __init__(self, model_name: str = "gemini-embedding-001") -> None:
        try:
            genai_mod = importlib.import_module("google.genai")
        except ImportError as exc:
            raise ImportError(
                "GeminiEmbedder requires optional dependency 'google-genai'. Install with: uv sync --extra gemini"
            ) from exc
        self._model_name = model_name
        self._client = genai_mod.Client()
        self._dim = 768

    @property
    def name(self) -> str:
        return f"gemini:{self._model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        resp = self._client.models.embed_content(model=self._model_name, contents=text)
        values = [float(x) for x in resp.embeddings[0].values]
        self._dim = len(values)
        return _l2_normalize(values)


def build_embedder(
    backend: str = "hashed",
    *,
    dim: int = 512,
    model_name: str | None = None,
) -> Embedder:
    """Instantiate an Embedder backend by name ('hashed', 'fastembed', or 'gemini')."""
    key = backend.strip().lower()
    if key == "hashed":
        return HashedSubwordEmbedder(dim=dim)
    if key == "fastembed":
        return FastEmbedder(model_name=model_name or "BAAI/bge-small-en-v1.5")
    if key == "gemini":
        return GeminiEmbedder(model_name=model_name or "gemini-embedding-001")
    raise ValueError(f"Unknown embedder backend '{backend}'. Choose from: hashed, fastembed, gemini.")
