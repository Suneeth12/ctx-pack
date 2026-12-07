"""Unit, API, CLI, and 40-query A/B evaluation tests for ctx-pack."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ctx_pack.api import create_app
from ctx_pack.chunker import chunk_directory, chunk_text
from ctx_pack.index import HybridIndex
from ctx_pack.models import PackRequest
from ctx_pack.packer import pack_context
from evals.run_ab_eval import run_ab_benchmark


def test_chunk_text_preserves_exact_line_coordinates() -> None:
    src = "\n".join(f"line_{i} = {i}" for i in range(1, 41))
    chunks = chunk_text("pkg/mod.py", src, max_lines=15, overlap_lines=3)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1 and chunks[0].end_line == 15
    assert chunks[1].start_line == 13 and chunks[1].end_line == 27
    assert chunks[0].citation == "pkg/mod.py:1-15"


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
    count = idx.upsert_chunks(chunk_directory(src_dir))
    assert count >= 2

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


def test_fastapi_pack_endpoint(tmp_path: Path) -> None:
    idx = HybridIndex(tmp_path / "api.sqlite")
    idx.upsert_chunks(chunk_text("server.py", "def handle_mcp_request():\n    return {'ok': True}\n"))
    client = TestClient(create_app(idx))

    assert client.get("/health").json()["indexed_chunks"] == 1
    resp = client.post("/pack", json={"query": "handle_mcp_request", "token_budget": 150})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["citations"] == ["server.py:1-2"]


def test_40_query_offline_ab_eval_passes() -> None:
    report = run_ab_benchmark()
    assert report["total_queries"] == 40
    assert report["all_passed"] is True
    assert report["refusal_accuracy"] == "10/10"
