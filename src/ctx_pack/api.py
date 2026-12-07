"""FastAPI HTTP gateway for ctx-pack hybrid retrieval and budget compilation."""

from __future__ import annotations

import os
from typing import Any

import uvicorn
from fastapi import FastAPI

from ctx_pack.index import HybridIndex
from ctx_pack.models import PackRequest, PackResult
from ctx_pack.packer import pack_context


def create_app(index: HybridIndex | None = None) -> FastAPI:
    active_index = index or HybridIndex(os.environ.get("CTX_PACK_DB", "ctx_pack.sqlite"))
    app = FastAPI(title="ctx-pack", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "indexed_chunks": active_index.count_chunks(),
            "embedder": active_index.embedder_name,
        }

    @app.post("/pack", response_model=PackResult)
    def pack(request: PackRequest) -> PackResult:
        return pack_context(active_index, request)

    return app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("CTX_PACK_PORT", "8081")))


if __name__ == "__main__":
    main()
