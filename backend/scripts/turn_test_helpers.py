"""Shared fakes and fixtures for turn-interface regression scripts.

Run scripts from backend/: PYTHONPATH=. .venv/bin/python scripts/test_*.py
"""

from __future__ import annotations

import os
import unittest
from contextlib import nullcontext
from typing import Any
from unittest.mock import AsyncMock, create_autospec, patch
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from pydantic import Field
from qdrant_client import QdrantClient

from app.graph.rag_graph import build_rag_graph
from app.graph.turn import (
    ResetEvent,
    SourcesEvent,
    TokenEvent,
    TurnResult,
)
from app.services.rerank import CohereReranker
from app.services.retrieve_from_qdrant import QueryEmbedder
from app.services.semantic_cache import CacheOptions, SemanticCache
from app.services.vision_llm import PathImageChatOpenAI

VECTOR = [1.0] + [0.0] * 1023
EMBEDDED = {"dense": VECTOR, "sparse": {"1": 0.5}}
CHUNKS = [
    {
        "chunk_id": "c1",
        "paper_id": "p1",
        "text": "Evidence",
        "score": 0.9,
        "payload": {},
    }
]


def search(
    query: str = "What is the evidence?",
    *,
    content: str = "Provisional text that should never be sent to chat.",
    **filters: Any,
) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=[
            {
                "name": "retrieve",
                "id": uuid4().hex,
                "args": {"query": query, **filters},
            }
        ],
    )


class ToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ScriptedImageChatModel(PathImageChatOpenAI):
    """PathImageChatOpenAI with scripted non-network responses."""

    responses: list[Any] = Field(default_factory=list)
    response_index: int = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _next_response(self) -> Any:
        item = self.responses[self.response_index]
        self.response_index += 1
        return item

    async def ainvoke(self, input, config=None, **kwargs):
        item = self._next_response()
        if isinstance(item, Exception):
            raise item
        return item

    async def astream(self, input, config=None, **kwargs):
        item = self._next_response()
        if isinstance(item, Exception):
            raise item
        if isinstance(item, AIMessage):
            if item.tool_calls or item.invalid_tool_calls:
                yield AIMessageChunk(
                    content="",
                    tool_calls=item.tool_calls,
                    invalid_tool_calls=item.invalid_tool_calls,
                    chunk_position="last",
                )
                return
            content = item.content if isinstance(item.content, str) else ""
            for position, character in enumerate(content):
                yield AIMessageChunk(
                    content=character,
                    chunk_position=(
                        "last" if position == len(content) - 1 else None
                    ),
                )
            return
        for piece in item.get("chunks", []):
            yield AIMessageChunk(content=piece)
        error = item.get("error")
        if error is not None:
            raise error


class CapturePrompts(BaseCallbackHandler):
    def __init__(self):
        self.prompts: list[list[Any]] = []
        self.metadata: list[dict[str, Any]] = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.prompts.extend(messages)
        self.metadata.append(kwargs.get("metadata") or {})


class TurnGraphTestCase(unittest.IsolatedAsyncioTestCase):
    """Shared fixture wiring a real graph facade to an in-memory cache."""

    collection_prefix = "ragwise_turn_test_"
    default_answer = "Answer [1]."

    async def asyncSetUp(self):
        telemetry = patch("app.graph.rag_graph.get_client")
        telemetry.start()
        self.addCleanup(telemetry.stop)
        propagation = patch(
            "app.graph.rag_graph.propagate_attributes",
            side_effect=lambda **kw: nullcontext(),
        )
        propagation.start()
        self.addCleanup(propagation.stop)
        self.live = os.environ.get("RAGWISE_TEST_QDRANT_URL")
        self.client = (
            QdrantClient(url=self.live, timeout=2)
            if self.live
            else QdrantClient(":memory:")
        )
        self.cache = SemanticCache(
            self.client,
            CacheOptions(
                collection=f"{self.collection_prefix}{uuid4().hex}"
            ),
        )
        await self.cache.initialize()
        reranker = create_autospec(CohereReranker, instance=True)
        reranker.model = "test"
        self.rerank_mock: AsyncMock = reranker.rerank
        self.rerank_mock.side_effect = lambda **kwargs: kwargs["chunks"]
        self.reranker: CohereReranker = reranker
        self.llm = ToolChatModel(
            responses=[search(), AIMessage(content=self.default_answer)]
        )

    async def asyncTearDown(self):
        if self.live:
            self.client.delete_collection(self.cache.options.collection)
        self.client.close()

    def graph(self, llm=None, **kwargs):
        return build_rag_graph(
            QueryEmbedder(),
            self.client,
            llm or self.llm,
            self.reranker,
            use_images=kwargs.pop("use_images", False),
            cache=self.cache,
            **kwargs,
        )

    async def collect(self, graph, turn, config=None):
        events = []
        result = None
        async for item in graph.stream_turn(turn, config=config):
            if isinstance(item, TurnResult):
                self.assertIsNone(result)
                result = item
            else:
                self.assertIsNone(result)
                self.assertIsInstance(item, (SourcesEvent, TokenEvent, ResetEvent))
                events.append(item)
        self.assertIsNotNone(result)
        return events, result
