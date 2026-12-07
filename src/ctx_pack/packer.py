"""Deterministic token-budget context packer with file:line citations and refusal threshold."""

from __future__ import annotations

from ctx_pack.index import HybridIndex
from ctx_pack.models import PackedEvidence, PackRequest, PackResult


def pack_context(index: HybridIndex, request: PackRequest) -> PackResult:
    """Retrieve ranked candidates, enforce refusal gate, and pack strictly within token_budget."""
    candidates = index.search(request.query, top_k=request.top_k, mode=request.mode)
    if not candidates or candidates[0].score < request.min_score:
        top_score = candidates[0].score if candidates else 0.0
        return PackResult(
            query=request.query,
            mode=request.mode,
            refused=True,
            refusal_reason=(
                f"Insufficient evidence (top_score={top_score:.4f} < min_score={request.min_score:.4f})."
            ),
            token_budget=request.token_budget,
            tokens_used=0,
            dropped_over_budget=0,
        )

    packed: list[PackedEvidence] = []
    citations: list[str] = []
    blocks: list[str] = []
    tokens_used = 0
    dropped = 0

    for item in candidates:
        if item.score < request.min_score:
            continue
        ch = item.chunk
        header = f"[{ch.citation}]"
        entry_tokens = ch.token_estimate + 8
        if tokens_used + entry_tokens > request.token_budget:
            dropped += 1
            continue
        tokens_used += entry_tokens
        citations.append(ch.citation)
        packed.append(
            PackedEvidence(
                citation=ch.citation,
                score=item.score,
                tokens=entry_tokens,
                text=ch.text,
            )
        )
        blocks.append(f"{header}\n{ch.text}")

    if not packed:
        return PackResult(
            query=request.query,
            mode=request.mode,
            refused=True,
            refusal_reason=(
                f"All {dropped} matching chunk(s) exceeded token_budget={request.token_budget}."
            ),
            token_budget=request.token_budget,
            tokens_used=0,
            dropped_over_budget=dropped,
        )

    return PackResult(
        query=request.query,
        mode=request.mode,
        refused=False,
        token_budget=request.token_budget,
        tokens_used=tokens_used,
        dropped_over_budget=dropped,
        citations=citations,
        items=packed,
        compiled_context="\n\n".join(blocks),
    )
