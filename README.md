# ctx-pack

**Token-budgeted hybrid BM25 (SQLite FTS5) + dense cosine Reciprocal Rank Fusion (RRF) context compiler with exact `file:line` provenance and weak-evidence refusal.**

Vector-only RAG pipelines frequently miss exact code identifiers (`SET TRANSACTION READ ONLY`, `OAuthSession`), silently spill past prompt token limits, and pass unrelated chunks to an LLM when the corpus has no answer. `ctx-pack` compiles deterministic, cited context strictly inside a caller-declared token budget with zero external API keys.

## Architecture

1. **Line-Preserving Chunker (`chunker.py`):** Splits code and Markdown into overlapping line windows preserving exact 1-based `path:start-end` citations.
2. **Hybrid SQLite FTS5 + Dense Vector Index (`index.py`, `embedder.py`):** Combines SQLite FTS5 BM25 exact identifier matching with deterministic L2-normalized subword + word dense vectors via Reciprocal Rank Fusion (`k=60`).
3. **Token-Budget Packer & Refusal Gate (`packer.py`):** Packs top-ranked citations strictly under `token_budget` and refuses explicitly (`refused=True`) when `top_score < min_score`.
4. **40-Query Offline A/B Eval Gate (`evals/run_ab_eval.py`):** Benchmarks `lexical` vs. `dense` vs. `hybrid` RRF across 30 exact-symbol + paraphrase queries and 10 out-of-domain refusal queries on every push in GitHub Actions.

## Quick Start

```bash
uv sync
uv run ruff check src tests evals
uv run pytest -v
uv run python evals/run_ab_eval.py --json
```

Index any local codebase and compile a cited context pack:

```bash
uv run ctx-pack index ./src --db ctx_pack.sqlite
uv run ctx-pack query "token budget refusal gate" --db ctx_pack.sqlite --budget 400
```

## License

MIT
