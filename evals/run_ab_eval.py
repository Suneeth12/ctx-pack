"""Offline 40-query A/B retrieval benchmark comparing lexical, dense, and hybrid RRF + refusal gate."""

from __future__ import annotations

import argparse
import json
from typing import Any

from ctx_pack.chunker import chunk_text
from ctx_pack.index import HybridIndex
from ctx_pack.models import PackRequest
from ctx_pack.packer import pack_context

CORPUS_DOCS: dict[str, str] = {
    "auth/oauth_session.py": (
        "class OAuthSession:\n"
        "    def __init__(self, access_token: str, claims: dict[str, str]):\n"
        "        self.access_token = access_token\n"
        "        self.claims = claims\n\n"
        "def propagate_proxy_claims(exchange_payload: dict) -> OAuthSession:\n"
        "    # Only verified OAuth proxy claims populate downstream MCP tool sessions.\n"
        "    return OAuthSession(exchange_payload['token'], exchange_payload.get('claims', {}))\n"
    ),
    "db/postgres_isolation.py": (
        "def run_readonly_query(conn, sql: str, timeout_ms: int = 3000):\n"
        "    with conn.cursor() as cur:\n"
        "        cur.execute('SET TRANSACTION READ ONLY')\n"
        "        cur.execute(f\"SET LOCAL statement_timeout = '{timeout_ms}ms'\")\n"
        "        cur.execute(sql)\n"
        "        rows = cur.fetchall()\n"
        "        conn.rollback()\n"
        "        return rows\n"
    ),
    "db/sql_ast_guard.py": (
        "BLOCKED_FUNCTIONS = {'pg_sleep', 'pg_read_file', 'dblink', 'lo_import'}\n"
        "def reject_writable_cte(root_ast):\n"
        "    # Walk the sqlglot AST recursively to block DELETE/INSERT/UPDATE inside WITH CTEs.\n"
        "    return 'FORBIDDEN_AST_NODE'\n"
    ),
    "db/explain_budget.py": (
        "def check_explain_cost(plan_json: list[dict], max_cost: float = 50000.0) -> bool:\n"
        "    total_cost = float(plan_json[0]['Plan']['Total Cost'])\n"
        "    return total_cost <= max_cost\n"
    ),
    "parsers/shell_expansion.rs": (
        "pub fn parse_balanced_param_expansion(input: &str) -> Vec<&str> {\n"
        "    // Single-pass O(n) brace depth tracker for ${...} shell parameter expansion.\n"
        "    // Handles nested and unclosed delimiters without quadratic backtracking.\n"
        "    vec![input]\n"
        "}\n"
    ),
    "graph/barrel_provenance.rs": (
        "pub struct ChainOriginEdges {\n"
        "    pub origin_module: String,\n"
        "    pub reexport_hops: Vec<String>,\n"
        "}\n"
        "// Tracks barrel re-export provenance across multi-hop index.ts chains.\n"
    ),
    "ast/member_chain.rs": (
        "pub fn member_chain_name(expr: &str) -> Option<String> {\n"
        "    // Unwraps NewExpression receivers such as new m.Widget().used() while keeping args.\n"
        "    Some(expr.to_string())\n"
        "}\n"
    ),
    "schema/memory_apply.py": (
        "def validate_nested_memory_payload(payload: dict, allowed_keys: set[str]) -> None:\n"
        "    # Reject unknown keys recursively inside memory.apply nested object schemas.\n"
        "    unknown = set(payload.keys()) - allowed_keys\n"
        "    if unknown:\n"
        "        raise ValueError(f'Unknown keys: {sorted(unknown)}')\n"
    ),
    "infra/socket_timeout.py": (
        "def read_unix_socket_until_eof(conn) -> bytes:\n"
        "    # On macOS AF_UNIX paths exceed 104 bytes under /var/folders unless using /tmp.\n"
        "    # Drain client writes to EOF before replying to prevent ECONNRESET.\n"
        "    chunks = []\n"
        "    while data := conn.recv(1024):\n"
        "        chunks.append(data)\n"
        "    return b''.join(chunks)\n"
    ),
    "ops/audit_jsonl.py": (
        "def write_immutable_audit_line(path: str, sql_sha256: str, rule_id: str, latency_ms: float):\n"
        "    # Append one structured JSONL trace per query for offline CI regression replay.\n"
        "    return {'sha256': sql_sha256, 'rule_id': rule_id, 'latency_ms': latency_ms}\n"
    ),
}


def build_eval_queries() -> list[dict[str, Any]]:
    """40 deterministic queries: 30 positive (exact symbols + morphological paraphrases) + 10 out-of-domain refusals."""
    positives = [
        ("Q01", "propagate_proxy_claims OAuthSession", "auth/oauth_session.py"),
        ("Q02", "verified oauth proxy token claims downstream tools", "auth/oauth_session.py"),
        ("Q03", "access_token claims propagation", "auth/oauth_session.py"),
        ("Q04", "SET TRANSACTION READ ONLY statement_timeout rollback", "db/postgres_isolation.py"),
        ("Q05", "run_readonly_query timeout postgres cursor", "db/postgres_isolation.py"),
        ("Q06", "preventing writes inside postgresql transactions", "db/postgres_isolation.py"),
        ("Q07", "reject_writable_cte BLOCKED_FUNCTIONS pg_sleep", "db/sql_ast_guard.py"),
        ("Q08", "sqlglot ast blocking delete inside with cte", "db/sql_ast_guard.py"),
        ("Q09", "pg_read_file dblink forbidden ast node", "db/sql_ast_guard.py"),
        ("Q10", "check_explain_cost Total Cost max_cost", "db/explain_budget.py"),
        ("Q11", "planner cost ceiling explain json budget", "db/explain_budget.py"),
        ("Q12", "rejecting expensive query plans above 50000", "db/explain_budget.py"),
        ("Q13", "parse_balanced_param_expansion brace depth", "parsers/shell_expansion.rs"),
        ("Q14", "linear time shell parameter expansion unclosed delimiters", "parsers/shell_expansion.rs"),
        ("Q15", "avoid quadratic backtracking when parsing shell braces", "parsers/shell_expansion.rs"),
        ("Q16", "ChainOriginEdges reexport_hops origin_module", "graph/barrel_provenance.rs"),
        ("Q17", "barrel re-export provenance across index.ts chains", "graph/barrel_provenance.rs"),
        ("Q18", "multi-hop module graph reexport tracking", "graph/barrel_provenance.rs"),
        ("Q19", "member_chain_name NewExpression Widget", "ast/member_chain.rs"),
        ("Q20", "unwrapping chained constructor receiver calls", "ast/member_chain.rs"),
        ("Q21", "preserving constructor arguments during member extraction", "ast/member_chain.rs"),
        ("Q22", "validate_nested_memory_payload allowed_keys", "schema/memory_apply.py"),
        ("Q23", "memory.apply unknown key rejection nested objects", "schema/memory_apply.py"),
        ("Q24", "rejecting drifted schema keys recursively", "schema/memory_apply.py"),
        ("Q25", "read_unix_socket_until_eof macOS AF_UNIX 104 bytes", "infra/socket_timeout.py"),
        ("Q26", "draining client socket to eof prevents ECONNRESET", "infra/socket_timeout.py"),
        ("Q27", "unix domain socket path length var folders tmp", "infra/socket_timeout.py"),
        ("Q28", "write_immutable_audit_line sql_sha256 rule_id", "ops/audit_jsonl.py"),
        ("Q29", "structured jsonl trace logging for ci regression replay", "ops/audit_jsonl.py"),
        ("Q30", "recording query latency and sha256 audit trail", "ops/audit_jsonl.py"),
    ]
    refusals = [
        ("R01", "kubernetes helm chart autoscaler replica pods"),
        ("R02", "sourdough bread fermentation hydration temperature"),
        ("R03", "quantum entanglement bell inequality photon spin"),
        ("R04", "medieval european cathedral gothic flying buttresses"),
        ("R05", "brazilian arabica coffee espresso extraction pressure"),
        ("R06", "formula one tire degradation aerodynamic downforce"),
        ("R07", "classical baroque cello concerto bow vibrato"),
        ("R08", "antarctic emperor penguin winter migration colonies"),
        ("R09", "volcanic basalt magma chamber tectonic subduction"),
        ("R10", "origami crane paper folding crease geometry"),
    ]
    items: list[dict[str, Any]] = [
        {"id": qid, "query": q, "expected_path": path, "expect_refused": False} for qid, q, path in positives
    ]
    items.extend({"id": qid, "query": q, "expected_path": None, "expect_refused": True} for qid, q in refusals)
    return items


def run_ab_benchmark() -> dict[str, Any]:
    index = HybridIndex(":memory:")
    for rel_path, body in CORPUS_DOCS.items():
        index.upsert_chunks(chunk_text(rel_path, body))

    queries = build_eval_queries()
    positives = [q for q in queries if not q["expect_refused"]]
    refusals = [q for q in queries if q["expect_refused"]]

    mode_stats: dict[str, dict[str, float]] = {}
    for mode in ("lexical", "dense", "hybrid"):
        hits_at_1 = 0
        hits_at_3 = 0
        rr_sum = 0.0
        for item in positives:
            res = index.search(item["query"], top_k=5, mode=mode)
            paths = [r.chunk.path for r in res]
            if item["expected_path"] in paths:
                rank = paths.index(item["expected_path"]) + 1
                rr_sum += 1.0 / rank
                if rank == 1:
                    hits_at_1 += 1
                if rank <= 3:
                    hits_at_3 += 1
        mode_stats[mode] = {
            "recall_at_1": round(hits_at_1 / len(positives), 4),
            "recall_at_3": round(hits_at_3 / len(positives), 4),
            "mrr_at_5": round(rr_sum / len(positives), 4),
        }

    refusal_correct = 0
    for item in refusals:
        packed = pack_context(index, PackRequest(query=item["query"], token_budget=400, mode="hybrid", min_score=0.014))
        if packed.refused:
            refusal_correct += 1

    budget_ok = True
    for item in positives[:10]:
        packed = pack_context(index, PackRequest(query=item["query"], token_budget=180, mode="hybrid", min_score=0.014))
        if packed.tokens_used > 180 or (not packed.refused and not packed.citations):
            budget_ok = False

    index.close()
    hybrid_mrr = mode_stats["hybrid"]["mrr_at_5"]
    all_passed = (
        hybrid_mrr >= 0.90
        and hybrid_mrr >= mode_stats["lexical"]["mrr_at_5"]
        and refusal_correct == len(refusals)
        and budget_ok
    )
    return {
        "total_queries": len(queries),
        "positive_queries": len(positives),
        "refusal_queries": len(refusals),
        "modes": mode_stats,
        "refusal_accuracy": f"{refusal_correct}/{len(refusals)}",
        "budget_and_citation_invariant": budget_ok,
        "all_passed": all_passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ctx-pack 40-query offline A/B retrieval evaluation.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_ab_benchmark()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"ctx-pack 40-query A/B: hybrid MRR@5={report['modes']['hybrid']['mrr_at_5']} "
            f"(lexical={report['modes']['lexical']['mrr_at_5']}, dense={report['modes']['dense']['mrr_at_5']}), "
            f"refusals={report['refusal_accuracy']}, passed={report['all_passed']}"
        )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
