from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient


def _load_example_env() -> None:
    """Fill missing settings from the tracked example for clean checkouts."""
    example = Path(__file__).resolve().parent.parent / ".env.example"
    for raw_line in example.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key.strip().upper(), value)


# Must run before importing test helpers or application modules, since building
# Settings requires the same variables as .env.
_load_example_env()

from app.services.semantic_cache import CacheOptions, SemanticCache  # noqa: E402
from tests.helpers import TurnGraphHarness  # noqa: E402


@pytest.fixture
def patched_graph_telemetry():
    with (
        patch("app.graph.rag_graph.get_client"),
        patch(
            "app.graph.rag_graph.propagate_attributes",
            side_effect=lambda **kw: nullcontext(),
        ),
    ):
        yield


@pytest.fixture
async def turn_graph(patched_graph_telemetry):
    live = os.environ.get("RAGWISE_TEST_QDRANT_URL")
    client = (
        QdrantClient(url=live, timeout=2) if live else QdrantClient(":memory:")
    )
    cache = SemanticCache(
        client,
        CacheOptions(
            collection=f"{TurnGraphHarness.collection_prefix}{uuid4().hex}"
        ),
    )
    await cache.initialize()
    try:
        yield TurnGraphHarness(client=client, cache=cache)
    finally:
        if live:
            client.delete_collection(cache.options.collection)
        client.close()
