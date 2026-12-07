"""Hybrid SQLite FTS5 BM25 + dense cosine vector index with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from ctx_pack.embedder import Embedder, HashedSubwordEmbedder, cosine_similarity
from ctx_pack.models import Chunk, ScoredChunk

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_FTS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "one", "two",
        "are", "was", "were", "has", "have", "not", "but", "how", "why", "what",
        "when", "where", "which", "can", "will", "use", "using",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    embedding_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    path,
    text,
    tokenize='unicode61 tokenchars _'
);
"""


def _build_fts_query(query: str) -> str:
    tokens = [t for t in _FTS_TOKEN_RE.findall(query) if len(t) >= 2 and t.lower() not in _FTS_STOPWORDS]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:16])


class HybridIndex:
    """Zero-dependency SQLite FTS5 + dense cosine index supporting lexical, dense, and RRF search."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        dim: int = 512,
        rrf_k: int = 60,
        embedder: Embedder | None = None,
    ) -> None:
        self._db_target = str(db_path)
        self._embedder: Embedder = embedder or HashedSubwordEmbedder(dim=dim)
        self._dim = self._embedder.dim
        self._rrf_k = rrf_k
        self._mem_conn: sqlite3.Connection | None = None
        if self._db_target == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:")
            self._mem_conn.row_factory = sqlite3.Row
            self._mem_conn.executescript(_SCHEMA_SQL)
        else:
            Path(self._db_target).resolve().parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._mem_conn is not None:
            yield self._mem_conn
            return
        conn = sqlite3.connect(self._db_target)
        try:
            conn.row_factory = sqlite3.Row
            yield conn
        finally:
            conn.close()

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        with self._connect() as conn:
            for ch in chunks:
                vec = self._embedder.embed(f"{ch.path}\n{ch.text}")
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (ch.chunk_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, path, start_line, end_line, text, token_estimate, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.chunk_id,
                        ch.path,
                        ch.start_line,
                        ch.end_line,
                        ch.text,
                        ch.token_estimate,
                        json.dumps(vec),
                    ),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, path, text) VALUES (?, ?, ?)",
                    (ch.chunk_id, ch.path, ch.text),
                )
            conn.commit()
        return len(chunks)

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"]) if row else 0

    def _load_all_chunks(self, conn: sqlite3.Connection) -> dict[str, tuple[Chunk, list[float]]]:
        rows = conn.execute("SELECT * FROM chunks").fetchall()
        out: dict[str, tuple[Chunk, list[float]]] = {}
        for r in rows:
            ch = Chunk(
                chunk_id=str(r["chunk_id"]),
                path=str(r["path"]),
                start_line=int(r["start_line"]),
                end_line=int(r["end_line"]),
                text=str(r["text"]),
                token_estimate=int(r["token_estimate"]),
            )
            out[ch.chunk_id] = (ch, json.loads(str(r["embedding_json"])))
        return out

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        mode: Literal["hybrid", "lexical", "dense"] = "hybrid",
    ) -> list[ScoredChunk]:
        with self._connect() as conn:
            store = self._load_all_chunks(conn)
            if not store:
                return []

            lexical_ranks: dict[str, int] = {}
            fts_q = _build_fts_query(query)
            if fts_q:
                fts_sql = (
                    "SELECT chunk_id, bm25(chunks_fts) AS rank_score "
                    "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank_score LIMIT ?"
                )
                rows = conn.execute(fts_sql, (fts_q, max(20, top_k * 3))).fetchall()
                for rank_idx, row in enumerate(rows, start=1):
                    lexical_ranks[str(row["chunk_id"])] = rank_idx

            q_vec = self._embedder.embed(query)
            dense_scored = [
                (cid, cosine_similarity(q_vec, vec))
                for cid, (_, vec) in store.items()
            ]
            dense_scored.sort(key=lambda kv: (-kv[1], kv[0]))
            dense_ranks = {
                cid: rank_idx
                for rank_idx, (cid, sim) in enumerate(dense_scored[: max(20, top_k * 3)], start=1)
                if sim > 0.22
            }
            dense_sims = dict(dense_scored)

            scored: list[ScoredChunk] = []
            for cid, (chunk, _) in store.items():
                l_rank = lexical_ranks.get(cid)
                d_rank = dense_ranks.get(cid)
                if mode == "lexical":
                    if l_rank is None:
                        continue
                    score = 1.0 / (self._rrf_k + l_rank)
                elif mode == "dense":
                    if d_rank is None:
                        continue
                    score = max(0.0, dense_sims.get(cid, 0.0))
                else:
                    if l_rank is None and d_rank is None:
                        continue
                    score = (
                        (1.0 / (self._rrf_k + l_rank) if l_rank is not None else 0.0)
                        + (1.0 / (self._rrf_k + d_rank) if d_rank is not None else 0.0)
                    )
                scored.append(
                    ScoredChunk(
                        chunk=chunk,
                        score=round(score, 6),
                        lexical_rank=l_rank,
                        dense_rank=d_rank,
                        mode=mode,
                    )
                )

            scored.sort(key=lambda item: (-item.score, item.chunk.path, item.chunk.start_line))
            return scored[:top_k]
