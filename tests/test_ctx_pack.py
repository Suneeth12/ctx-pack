"""Unit, protocol, API, CLI, and 40-query A/B evaluation tests for ctx-pack."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ctx_pack.api import create_app
from ctx_pack.chunker import chunk_directory, chunk_text, estimate_tokens
from ctx_pack.cli import main as cli_main
from ctx_pack.embedder import (
    Embedder,
    HashedSubwordEmbedder,
    build_embedder,
    cosine_similarity,
    embed_text,
)
from ctx_pack.index import HybridIndex
from ctx_pack.models import PackRequest
from ctx_pack.packer import pack_context
from evals.run_ab_eval import run_ab_benchmark


class _KeywordStubEmbedder:
    """Deterministic 4-dim test embedder proving HybridIndex works with any Embedder Protocol."""

    @property
    def name(self) -> str:
        return "stub-4d"

    @property
    def dim(self) -> int:
        return 4

    def embed(self, text: str) -> list[float]:
        low = text.lower()
        raw = [
            1.0 if "oauth" in low or "token" in low else 0.0,
            1.0 if "postgres" in low or "readonly" in low else 0.0,
            1.0 if "budget" in low or "pack" in low else 0.0,
            0.05,
        ]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]


def test_chunk_text_preserves_exact_line_coordinates() -> None:
    src = "\n".join(f"line_{i} = {i}" for i in range(1, 41))
    chunks = chunk_text("pkg/mod.py", src, max_lines=15, overlap_lines=3)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1 and chunks[0].end_line == 15
    assert chunks[1].start_line == 13 and chunks[1].end_line == 27
    assert chunks[0].citation == "pkg/mod.py:1-15"


def test_chunk_text_empty_and_whitespace_only() -> None:
    assert chunk_text("empty.py", "") == []
    assert chunk_text("blank.py", "   \n\n  ") == []


def test_estimate_tokens_monotonic_and_positive() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("hello world") < estimate_tokens("hello world " * 10)


def test_chunk_directory_skips_ignored_and_hidden_dirs(tmp_path: Path) -> None:
    (tmp_path / "good.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.py").write_text("SECRET = 'x'\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (tmp_path / "binary.png").write_bytes(b"\x89PNG\r\n")

    chunks = chunk_directory(tmp_path)
    assert [c.path for c in chunks] == ["good.py"]


def test_hashed_embedder_is_deterministic_and_unit_normalized() -> None:
    emb = HashedSubwordEmbedder(dim=128)
    assert isinstance(emb, Embedder)
    v1 = emb.embed("SET TRANSACTION READ ONLY")
    v2 = emb.embed("SET TRANSACTION READ ONLY")
    assert v1 == v2
    assert len(v1) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


def test_embed_text_empty_and_cosine_dimension_mismatch() -> None:
    assert embed_text("!!!", dim=32) == [0.0] * 32
    with pytest.raises(ValueError, match="dimensions must match"):
        cosine_similarity([1.0, 0.0], [1.0])


def test_build_embedder_validation_and_optional_guards() -> None:
    hashed = build_embedder("hashed", dim=64)
    assert hashed.name == "hashed-subword-64"
    with pytest.raises(ValueError, match="at least 16"):
        HashedSubwordEmbedder(dim=8)
    with pytest.raises(ValueError, match="Unknown embedder backend"):
        build_embedder("nonexistent")


def test_custom_embedder_protocol_injection() -> None:
    stub = _KeywordStubEmbedder()
    assert isinstance(stub, Embedder)
    idx = HybridIndex(":memory:", embedder=stub)
    idx.upsert_chunks(chunk_text("auth.py", "verify oauth token claims"))
    idx.upsert_chunks(chunk_text("db.py", "postgres readonly transaction"))

    hits = idx.search("oauth token", mode="dense", top_k=2)
    assert idx.embedder_name == "stub-4d"
    assert hits[0].chunk.path == "auth.py"
    idx.close()


def test_empty_index_returns_refusal() -> None:
    idx = HybridIndex(":memory:")
    assert idx.count_chunks() == 0
    res = pack_context(idx, PackRequest(query="anything", token_budget=200))
    assert res.refused is True
    assert res.tokens_used == 0
    idx.close()


def test_upsert_is_idempotent_and_handles_empty_list() -> None:
    idx = HybridIndex(":memory:")
    assert idx.upsert_chunks([]) == 0
    chunks = chunk_text("mod.py", "def alpha():\n    return 42\n")
    assert idx.upsert_chunks(chunks) == 1
    assert idx.upsert_chunks(chunks) == 1
    assert idx.count_chunks() == 1
    idx.close()


@pytest.mark.parametrize(
    "weird_query",
    [
        'OAuthSession: "token" AND (NOT OR *)',
        "SET TRANSACTION READ ONLY; -- comment",
        "path/to/file.py:12-24 [brackets] {braces}",
    ],
)
def test_fts5_sanitizes_punctuation_and_operators(weird_query: str) -> None:
    idx = HybridIndex(":memory:")
    idx.upsert_chunks(chunk_text("auth.py", "class OAuthSession:\n    token = 'ok'\n"))
    idx.upsert_chunks(chunk_text("db.py", "SET TRANSACTION READ ONLY\n"))
    # Must never raise sqlite3.OperationalError on FTS5 syntax characters.
    results = idx.search(weird_query, mode="hybrid", top_k=5)
    assert isinstance(results, list)
    idx.close()


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_all_three_retrieval_modes_find_exact_symbol(mode: str) -> None:
    idx = HybridIndex(":memory:")
    idx.upsert_chunks(chunk_text("guard.py", "def reject_writable_cte():\n    return 'FORBIDDEN_AST_NODE'\n"))
    idx.upsert_chunks(chunk_text("other.py", "def format_date():\n    return '2026-05-01'\n"))
    hits = idx.search("reject_writable_cte", mode=mode, top_k=2)  # type: ignore[arg-type]
    assert hits and hits[0].chunk.path == "guard.py"
    idx.close()


@pytest.mark.parametrize("budget", [40, 80, 150, 400])
def test_packer_never_exceeds_token_budget(budget: int) -> None:
    idx = HybridIndex(":memory:")
    for i in range(6):
        body = "\n".join(f"token_budget_line_{i}_{j} = 'value_{j}'" for j in range(12))
        idx.upsert_chunks(chunk_text(f"mod_{i}.py", body, max_lines=12))

    res = pack_context(idx, PackRequest(query="token_budget_line value", token_budget=budget, min_score=0.005))
    assert res.tokens_used <= budget
    if not res.refused:
        assert len(res.citations) == len(res.items) >= 1
    idx.close()


def test_packer_refuses_when_matching_chunk_exceeds_tiny_budget() -> None:
    idx = HybridIndex(":memory:")
    long_doc = "\n".join(f"unique_oversized_symbol_{i} = 'payload_value_{i}'" for i in range(20))
    idx.upsert_chunks(chunk_text("huge.py", long_doc, max_lines=20))

    res = pack_context(idx, PackRequest(query="unique_oversized_symbol_1", token_budget=40, min_score=0.005))
    assert res.refused is True
    assert res.dropped_over_budget >= 1
    assert "exceeded token_budget=40" in (res.refusal_reason or "")
    idx.close()


def test_hybrid_index_enforces_token_budget_and_refusal_gate(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "auth.py").write_text(
        "def verify_oauth_claims(token_claims: dict) -> bool:\n"
        "    return 'sub' in token_claims and 'scope' in token_claims\n",
        encoding="utf-8",
    )
    (src_dir / "db.py").write_text(
        "def enforce_readonly_tx(cursor) -> None:\n"
        "    cursor.execute('SET TRANSACTION READ ONLY')\n" * 8,
        encoding="utf-8",
    )

    idx = HybridIndex(tmp_path / "index.sqlite")
    assert idx.upsert_chunks(chunk_directory(src_dir)) >= 2

    ok = pack_context(idx, PackRequest(query="verify_oauth_claims scope", token_budget=120, mode="hybrid"))
    assert ok.refused is False
    assert ok.tokens_used <= 120
    assert any(c.startswith("auth.py:1-") for c in ok.citations)

    refused = pack_context(
        idx,
        PackRequest(query="sourdough fermentation temperature yeast", token_budget=200, mode="hybrid", min_score=0.014),
    )
    assert refused.refused is True
    assert refused.tokens_used == 0


def test_fastapi_pack_endpoint_and_validation(tmp_path: Path) -> None:
    idx = HybridIndex(tmp_path / "api.sqlite")
    idx.upsert_chunks(chunk_text("server.py", "def handle_mcp_request():\n    return {'ok': True}\n"))
    client = TestClient(create_app(idx))

    health = client.get("/health").json()
    assert health["indexed_chunks"] == 1
    assert health["embedder"] == "hashed-subword-512"

    resp = client.post("/pack", json={"query": "handle_mcp_request", "token_budget": 150})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["citations"] == ["server.py:1-2"]

    bad = client.post("/pack", json={"query": "handle_mcp_request", "token_budget": 10})
    assert bad.status_code == 422


def test_cli_index_and_query_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    (src / "guide.md").write_text("# Guard\nAlways run SET TRANSACTION READ ONLY.\n", encoding="utf-8")
    db = tmp_path / "cli.sqlite"

    assert cli_main(["index", str(src), "--db", str(db), "--embedder", "hashed"]) == 0
    idx_out = json.loads(capsys.readouterr().out)
    assert idx_out["indexed_chunks"] == 1
    assert idx_out["embedder"] == "hashed-subword-512"

    assert cli_main(["query", "SET TRANSACTION READ ONLY", "--db", str(db), "--budget", "200", "--json"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["refused"] is False
    assert q_out["citations"] == ["guide.md:1-2"]

    assert cli_main(["query", "sourdough bread yeast", "--db", str(db), "--budget", "200"]) == 0
    assert "REFUSED:" in capsys.readouterr().out


def test_40_query_offline_ab_eval_passes() -> None:
    report = run_ab_benchmark()
    assert report["total_queries"] == 40
    assert report["all_passed"] is True
    assert report["refusal_accuracy"] == "10/10"
