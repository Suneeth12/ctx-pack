"""CLI entrypoint for ctx-pack indexing and token-budgeted retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctx_pack.chunker import chunk_directory
from ctx_pack.embedder import build_embedder
from ctx_pack.index import HybridIndex
from ctx_pack.models import PackRequest
from ctx_pack.packer import pack_context


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctx-pack", description="Token-budgeted hybrid BM25 + dense RRF compiler.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Index a directory of source/docs into SQLite FTS5 + dense vectors.")
    p_idx.add_argument("source_dir", type=Path)
    p_idx.add_argument("--db", type=Path, default=Path("ctx_pack.sqlite"))
    p_idx.add_argument("--embedder", choices=("hashed", "fastembed", "gemini"), default="hashed")

    p_q = sub.add_parser("query", help="Retrieve and pack file:line-cited context within a hard token budget.")
    p_q.add_argument("query_text")
    p_q.add_argument("--db", type=Path, default=Path("ctx_pack.sqlite"))
    p_q.add_argument("--budget", type=int, default=600)
    p_q.add_argument("--mode", choices=("hybrid", "lexical", "dense"), default="hybrid")
    p_q.add_argument("--min-score", type=float, default=0.014)
    p_q.add_argument("--embedder", choices=("hashed", "fastembed", "gemini"), default="hashed")
    p_q.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    embedder = build_embedder(args.embedder)
    if args.cmd == "index":
        chunks = chunk_directory(args.source_dir)
        idx = HybridIndex(args.db, embedder=embedder)
        written = idx.upsert_chunks(chunks)
        print(
            json.dumps(
                {"indexed_chunks": written, "embedder": idx.embedder_name, "db": str(args.db.resolve())},
                indent=2,
            )
        )
        return 0

    idx = HybridIndex(args.db, embedder=embedder)
    res = pack_context(
        idx,
        PackRequest(query=args.query_text, token_budget=args.budget, mode=args.mode, min_score=args.min_score),
    )
    if args.json:
        print(res.model_dump_json(indent=2))
    elif res.refused:
        print(f"REFUSED: {res.refusal_reason}")
    else:
        print(res.compiled_context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
