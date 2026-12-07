"""Line-preserving code and Markdown chunker tracking exact start_line..end_line coordinates."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from ctx_pack.models import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_DEFAULT_EXTS = frozenset({".py", ".md", ".txt", ".sql", ".ts", ".rs", ".toml", ".yaml", ".yml"})


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~1.3x word/punctuation units, never zero)."""
    units = len(_TOKEN_RE.findall(text))
    return max(1, math.ceil(units * 1.15))


def chunk_text(
    rel_path: str,
    content: str,
    *,
    max_lines: int = 24,
    overlap_lines: int = 4,
) -> list[Chunk]:
    """Split content into overlapping line windows preserving exact 1-based line spans."""
    lines = content.splitlines()
    if not lines:
        return []
    step = max(1, max_lines - overlap_lines)
    chunks: list[Chunk] = []
    idx = 0
    while idx < len(lines):
        end = min(len(lines), idx + max_lines)
        block = "\n".join(lines[idx:end]).strip()
        if block:
            start_line = idx + 1
            end_line = end
            raw_key = f"{rel_path}:{start_line}-{end_line}:{block}"
            cid = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    path=rel_path.replace("\\", "/"),
                    start_line=start_line,
                    end_line=end_line,
                    text=block,
                    token_estimate=estimate_tokens(block),
                )
            )
        if end >= len(lines):
            break
        idx += step
    return chunks


def chunk_directory(
    root: Path | str,
    *,
    extensions: frozenset[str] = _DEFAULT_EXTS,
    max_lines: int = 24,
    overlap_lines: int = 4,
) -> list[Chunk]:
    """Walk root deterministically and emit line-accurate chunks for all matching source files."""
    base = Path(root).resolve()
    out: list[Chunk] = []
    for fp in sorted(base.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in extensions:
            continue
        ignored_dirs = {"node_modules", "__pycache__", "dist", "build"}
        if any(part.startswith(".") or part in ignored_dirs for part in fp.relative_to(base).parts):
            continue
        rel = fp.relative_to(base).as_posix()
        text = fp.read_text(encoding="utf-8", errors="replace")
        out.extend(chunk_text(rel, text, max_lines=max_lines, overlap_lines=overlap_lines))
    return out
