# ctx-pack

**Token-budgeted hybrid BM25 (SQLite FTS5) + pluggable dense cosine Reciprocal Rank Fusion (RRF) context compiler with exact `file:line` provenance and weak-evidence refusal.**

Vector-only RAG pipelines frequently miss exact code identifiers (`SET TRANSACTION READ ONLY`, `OAuthSession`), silently spill past prompt token limits, and pass unrelated chunks to an LLM when the corpus has no answer. `ctx-pack` compiles deterministic, cited context strictly inside a caller-declared token budget and fails closed (`refused=True`) when evidence is weak.

## How Hybrid RRF Works

For every query, `ctx-pack` runs two independent rankers over SQLite:

1. **Lexical BM25 (`SQLite FTS5`):** Exact identifier and code-token ranking with punctuation sanitization so symbols like `OAuthSession`, `pg_sleep`, or `SET TRANSACTION READ ONLY` never get blurred.
2. **Dense Cosine (`Embedder` Protocol):** Swappable dense vector ranker via a clean Python `Protocol`:
   - `hashed` (**default offline CI backend**): `HashedSubwordEmbedder` — deterministic 512-dim L2-normalized word + character 3/4-gram vectors. Zero model downloads, zero API keys, millisecond CI latency, and strong morphological recall (`validate` ↔ `validating`).
   - `fastembed` (**optional local ONNX neural backend**, `uv sync --extra neural`): `FastEmbedder` running `BAAI/bge-small-en-v1.5` locally on CPU/ONNX for semantic cross-vocabulary queries.
   - `gemini` (**optional remote neural backend**, `uv sync --extra gemini`): `GeminiEmbedder` via `google-genai`.
3. **Reciprocal Rank Fusion (`k = 60`):**
   $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{rank}_{\text{dense}}(d)}$$
4. **Hard Token-Budget Packing & Refusal Gate (`packer.py`):** Packs top-ranked chunks strictly inside `token_budget` with `path:start-end` citations, and refuses explicitly (`refused=True`, `tokens_used=0`) when `top_score < min_score` or no chunk fits the budget.

## Offline 40-Query A/B Benchmark

Measured on the built-in 40-query corpus (`30` exact-symbol + paraphrase queries, `10` out-of-domain refusal queries) on every push in GitHub Actions:

| Retrieval Mode | Recall@1 | Recall@3 | MRR@5 | Out-of-Domain Refusals |
| :--- | :---: | :---: | :---: | :---: |
| Lexical only (SQLite FTS5 BM25) | `0.9000` | `0.9000` | `0.9000` | — |
| Dense only (`HashedSubwordEmbedder`) | `0.9333` | `0.9333` | `0.9333` | — |
| **Hybrid RRF (`k=60`)** | **`0.9667`** | **`0.9667`** | **`0.9667`** | **`10/10` (`100%`)** |

## Quick Start & Verification

```bash
uv sync
uv run ruff check src tests evals
uv run mypy src
uv run pytest -v --cov=ctx_pack --cov-report=term-missing
uv run python evals/run_ab_eval.py --json
```

### CLI Usage

```bash
# Index any local codebase (add --embedder fastembed after `uv sync --extra neural`)
uv run ctx-pack index ./src --db ctx_pack.sqlite --embedder hashed

# Retrieve strictly within a 400-token prompt budget with exact file:line citations
uv run ctx-pack query "token budget refusal gate" --db ctx_pack.sqlite --budget 400 --json
```

### FastAPI Service

```bash
CTX_PACK_DB=ctx_pack.sqlite uv run python -m ctx_pack.api
# GET  http://127.0.0.1:8081/health
# POST http://127.0.0.1:8081/pack  {"query": "SET TRANSACTION READ ONLY", "token_budget": 400}
```

## License

MIT
