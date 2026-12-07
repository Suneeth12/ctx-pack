"""Strict Pydantic v2 contracts for ctx-pack indexing, retrieval, and token-budget packing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Chunk(BaseModel):
    """Line-indexed source slice carrying exact file:line provenance."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    text: str
    token_estimate: int = Field(ge=1)

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


class ScoredChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None
    mode: Literal["hybrid", "lexical", "dense"] = "hybrid"


class PackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_048)
    token_budget: int = Field(default=600, ge=40, le=16_000)
    top_k: int = Field(default=8, ge=1, le=50)
    mode: Literal["hybrid", "lexical", "dense"] = "hybrid"
    min_score: float = Field(default=0.014, ge=0.0)


class PackedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation: str
    score: float
    tokens: int
    text: str


class PackResult(BaseModel):
    """Deterministic packed prompt context with refusal status and token accounting."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode: Literal["hybrid", "lexical", "dense"]
    refused: bool
    refusal_reason: str | None = None
    token_budget: int
    tokens_used: int
    dropped_over_budget: int
    citations: list[str] = Field(default_factory=list)
    items: list[PackedEvidence] = Field(default_factory=list)
    compiled_context: str = ""
