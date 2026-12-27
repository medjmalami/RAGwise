from __future__ import annotations

import os
from contextlib import nullcontext
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient

from tests.helpers import TurnGraphHarness, make_cache


@pytest.fixture
async def turn_graph():
    with (
        patch("app.graph.rag_graph.get_client"),
        patch(
            "app.graph.rag_graph.propagate_attributes",
            side_effect=lambda **kw: nullcontext(),
        ),
    ):
        live = os.environ.get("RAGWISE_TEST_QDRANT_URL")
        client = (
            QdrantClient(url=live, timeout=2)
            if live
            else QdrantClient(":memory:")
        )
        cache = make_cache(client)
        await cache.initialize()
        try:
            yield TurnGraphHarness(client=client, cache=cache, live=live)
        finally:
            if live:
                client.delete_collection(cache.options.collection)
            client.close()
