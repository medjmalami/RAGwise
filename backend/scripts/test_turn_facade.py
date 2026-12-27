"""Focused checks for the typed turn contract and RAG graph facade.

Run from backend: PYTHONPATH=. .venv/bin/python scripts/test_turn_facade.py
"""

import copy
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, create_autospec, patch
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import Field, ValidationError
from qdrant_client import QdrantClient

from app.graph import rag_graph as rag_graph_module
from app.graph import turn as turn_contract
from app.graph.rag_graph import (
    NO_DOCS_ANSWER,
    PARTIAL_SEARCH_ANSWER,
    SEARCH_FAILED_ANSWER,
    RagGraph,
    build_rag_graph,
)
from app.graph.turn import (
    CacheOutcome,
    GenerationError,
    HistoryMessage,
    ResetEvent,
    Source,
    SourceImage,
    SourcesEvent,
    TokenEvent,
    TurnInput,
    TurnResult,
    TurnRunner,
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


def chunk(
    chunk_id="c1", paper_id="p1", text="Evidence", score=0.9, payload=None, **extra
):
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "text": text,
        "score": score,
        "payload": {} if payload is None else payload,
        **extra,
    }


def search(query="What is the evidence?", **filters):
    return AIMessage(
        content="Provisional text that should never be sent to chat.",
        tool_calls=[
            {"name": "retrieve", "id": uuid4().hex, "args": {"query": query, **filters}}
        ],
    )


class ToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ChunkedToolChatModel(ToolChatModel):
    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        response = self.responses[self.i]
        if self.i < len(self.responses) - 1:
            self.i += 1
        else:
            self.i = 0
        text = response.content if isinstance(response.content, str) else ""
        for position, character in enumerate(text):
            chunk_position = "last" if position == len(text) - 1 else None
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=character, chunk_position=chunk_position
                )
            )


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
            for character in content:
                yield AIMessageChunk(content=character)
            return
        for piece in item.get("chunks", []):
            yield AIMessageChunk(content=piece)
        error = item.get("error")
        if error is not None:
            raise error


class TurnContractTests(unittest.TestCase):
    def test_turn_input_defaults_and_extra_fields_ignored(self):
        turn = TurnInput(
            query="What is RAG?",
            history=[
                {
                    "id": 7,
                    "role": "user",
                    "content": "Earlier question",
                    "paper_ids": ["2401.00001"],
                    "ignored": True,
                },
                {"role": "assistant", "content": "Earlier answer"},
            ],
            extra_field="ignored",
        )

        self.assertEqual(turn.query, "What is RAG?")
        self.assertEqual(turn.top_k, 5)
        self.assertIsNone(turn.summary)
        self.assertEqual(len(turn.history), 2)
        self.assertIsInstance(turn.history[0], HistoryMessage)
        self.assertEqual(turn.history[0].paper_ids, ["2401.00001"])
        self.assertIsNone(turn.history[1].paper_ids)

        overridden = TurnInput(query="q", summary="Earlier turns", top_k=2)
        self.assertEqual(overridden.top_k, 2)
        self.assertEqual(overridden.summary, "Earlier turns")
        self.assertIn("summary", TurnInput.model_fields)
        self.assertNotIn("history_summary", TurnInput.model_fields)

    def test_canonical_source_and_events_are_json_ready(self):
        source = Source(
            score=0.8,
            retrieval_score=0.42,
            hybrid_rank=3,
            chunk_id="c1",
            paper_id="p1",
            text="Passage",
            payload={"title": "Paper"},
            images=[SourceImage(path="p1/figure.png", n=1)],
        )
        empty_images = Source(chunk_id="c2")
        self.assertEqual(empty_images.images, [])

        sources = SourcesEvent(data=[source.model_dump(mode="json")])
        token = TokenEvent(data={"text": "Hello"})
        reset = ResetEvent()

        self.assertEqual(sources.name, "sources")
        self.assertEqual(sources.data[0]["chunk_id"], "c1")
        self.assertEqual(sources.data[0]["retrieval_score"], 0.42)
        self.assertEqual(sources.data[0]["hybrid_rank"], 3)
        self.assertEqual(sources.data[0]["images"], [{"path": "p1/figure.png", "n": 1}])
        self.assertEqual(token.name, "token")
        self.assertEqual(token.data, {"text": "Hello"})
        self.assertEqual(reset.name, "reset")
        self.assertEqual(reset.data, {})

    def test_turn_result_derives_ordered_image_references(self):
        result = TurnResult(
            answer="Answer",
            sources=[
                Source(
                    chunk_id="c1",
                    paper_id="p1",
                    images=[
                        SourceImage(path="p1/fig1.png", n=1),
                        SourceImage(path="p1/fig2.png", n=2),
                    ],
                ),
                Source(chunk_id="c2", paper_id="p2"),
                Source(
                    chunk_id="c3",
                    paper_id="p3",
                    images=[SourceImage(path="p3/fig3.png", n=3)],
                ),
            ],
            cache_outcome=CacheOutcome(status="miss"),
        )

        self.assertEqual(
            result.image_references,
            [
                {
                    "n": 1,
                    "chunk_id": "c1",
                    "paper_id": "p1",
                    "path": "p1/fig1.png",
                },
                {
                    "n": 2,
                    "chunk_id": "c1",
                    "paper_id": "p1",
                    "path": "p1/fig2.png",
                },
                {
                    "n": 3,
                    "chunk_id": "c3",
                    "paper_id": "p3",
                    "path": "p3/fig3.png",
                },
            ],
        )
        self.assertEqual(
            TurnResult(
                answer="Direct reply",
                cache_outcome=CacheOutcome(status="skipped"),
            ).image_references,
            [],
        )

    def test_cache_outcome_and_token_payload_reject_invalid_values(self):
        for status in ("hit", "miss", "error", "skipped"):
            self.assertEqual(CacheOutcome(status=status).status, status)
        for write_status in ("pending", "written", "skipped", "error"):
            outcome = CacheOutcome(status="miss", write_status=write_status)
            self.assertEqual(outcome.write_status, write_status)
        for skip_reason in (
            "disabled",
            "follow_up",
            "invalid_payload",
            "writes_disabled",
            "no_embedding",
            "no_chunks",
            "retrieval_failed",
            "fallback",
            "empty_answer",
            "abstention",
        ):
            outcome = CacheOutcome(status="skipped", skip_reason=skip_reason)
            self.assertEqual(outcome.skip_reason, skip_reason)
        self.assertIsNone(
            CacheOutcome(status="skipped", skip_reason=None).skip_reason
        )
        for kwargs in (
            {"status": "unknown"},
            {"status": "hit", "write_status": "unknown"},
            {"status": "skipped", "skip_reason": "unknown"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                CacheOutcome(**kwargs)
        self.assertEqual(TokenEvent(data={"text": "ok"}).data, {"text": "ok"})
        with self.assertRaises(ValidationError):
            TokenEvent(data={"text": 1})

    def test_cache_outcome_turn_result_and_generation_error(self):
        cache = CacheOutcome(
            status="hit",
            score=0.99,
            write_status="skipped",
            skip_reason=None,
        )
        result = TurnResult(
            answer="Supported answer [1].",
            sources=[Source(chunk_id="c1", text="Evidence")],
            rewritten_query="rewritten",
            search_queries=["rewritten"],
            rerank_fallback=False,
            image_fallback=True,
            cache_outcome=cache,
        )

        self.assertEqual(result.answer, "Supported answer [1].")
        self.assertEqual(result.cache_outcome.status, "hit")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertIsNone(result.cache_outcome.skip_reason)
        self.assertEqual(result.cache_outcome.score, 0.99)
        self.assertFalse(hasattr(result, "cache"))
        with self.assertRaises(ValidationError):
            TurnResult(answer="Answer", cache=cache)
        self.assertTrue(issubclass(GenerationError, Exception))
        self.assertFalse(hasattr(turn_contract, "RetrievalError"))


class RagGraphFacadeTests(unittest.IsolatedAsyncioTestCase):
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
            CacheOptions(collection="ragwise_turn_facade_test_" + uuid4().hex),
        )
        await self.cache.initialize()
        reranker = create_autospec(CohereReranker, instance=True)
        reranker.model = "test"
        self.rerank_mock: AsyncMock = reranker.rerank
        self.rerank_mock.side_effect = lambda **kwargs: kwargs["chunks"]
        self.reranker: CohereReranker = reranker
        self.llm = ToolChatModel(responses=[search(), AIMessage(content="Answer [1].")])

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

    async def test_canonical_sources_and_typed_result_fields(self):
        known_paper = "2608.13410v1"
        chunks_data = [
            chunk(
                "c1",
                known_paper,
                "First evidence [1]",
                score=0.7,
                payload={"title": "Existing Title", "custom": True},
                retrieval_score=0.03,
                hybrid_rank=2,
            ),
            chunk(
                "c2",
                "9999.99999",
                "Second evidence [2]",
                score=0.4,
                payload={"source": "x"},
                retrieval_score=0.02,
                hybrid_rank=1,
            ),
        ]
        self.llm = ToolChatModel(
            responses=[search("find evidence"), AIMessage(content="Final [1] [2].")]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(chunks_data)],
            ) as retrieve,
        ):
            events, result = await self.collect(
                self.graph(use_cache=False),
                TurnInput(query="find evidence", top_k=2),
            )

        self.assertEqual(result.answer, "Final [1] [2].")
        self.assertEqual([source.chunk_id for source in result.sources], ["c1", "c2"])
        first, second = result.sources
        self.assertIsInstance(first, Source)
        self.assertEqual(first.paper_id, known_paper)
        self.assertEqual(first.text, "First evidence [1]")
        self.assertEqual(first.score, 0.7)
        self.assertEqual(first.retrieval_score, 0.03)
        self.assertEqual(first.hybrid_rank, 1)
        self.assertEqual(first.images, [])
        self.assertEqual(first.payload["title"], "Existing Title")
        self.assertEqual(first.payload["custom"], True)
        self.assertEqual(first.payload["year"], "2026")
        self.assertTrue(first.payload["authors"])
        self.assertEqual(second.hybrid_rank, 2)
        self.assertEqual(second.payload, {"source": "x"})
        self.assertEqual(second.images, [])
        self.assertEqual(result.rewritten_query, "find evidence")
        self.assertEqual(result.search_queries, ["find evidence"])
        self.assertFalse(result.rerank_fallback)
        self.assertFalse(result.image_fallback)
        self.assertEqual(result.cache_outcome.status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "disabled")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertIsNone(result.cache_outcome.score)
        self.assertEqual(
            events,
            [
                SourcesEvent(
                    data=[source.model_dump(mode="json") for source in result.sources]
                ),
                TokenEvent(data={"text": result.answer}),
            ],
        )
        self.assertEqual(retrieve.call_args.kwargs["k"], 50)
        self.assertEqual(self.rerank_mock.await_args.kwargs["top_n"], 2)
        graph = self.graph(use_cache=False)
        self.assertIsInstance(graph, RagGraph)
        self.assertIsInstance(graph, TurnRunner)

    async def test_direct_reply_emits_empty_sources_then_complete_token(self):
        llm = ToolChatModel(responses=[AIMessage(content="Hello!")])
        with (
            patch(
                "app.graph.rag_graph.embed_query", return_value=EMBEDDED
            ) as embed,
            patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
        ):
            events, result = await self.collect(
                self.graph(llm, use_cache=True), TurnInput(query="Hi")
            )

        self.assertEqual(result.answer, "Hello!")
        self.assertEqual(result.sources, [])
        self.assertEqual(result.cache_outcome.status, "miss")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "no_chunks")
        self.assertEqual(embed.call_count, 1)
        retrieve.assert_not_called()
        self.assertEqual(
            events,
            [SourcesEvent(data=[]), TokenEvent(data={"text": "Hello!"})],
        )

    async def test_cache_miss_hit_followup_and_write_skips(self):
        llm = ToolChatModel(
            responses=[search(), AIMessage(content="Supported [1].")]
        )
        graph = self.graph(llm, use_cache=True)
        with (
            patch(
                "app.graph.rag_graph.embed_query", return_value=EMBEDDED
            ) as embed,
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=lambda **kw: copy.deepcopy(CHUNKS),
            ) as retrieve,
        ):
            first = await graph.run_turn(
                TurnInput(query="What is the evidence?")
            )
            self.assertEqual(first.cache_outcome.status, "miss")
            self.assertEqual(first.cache_outcome.write_status, "written")
            self.assertIsNone(first.cache_outcome.skip_reason)
            self.assertIsNone(first.cache_outcome.score)
            self.assertEqual(first.answer, "Supported [1].")
            self.assertEqual([source.chunk_id for source in first.sources], ["c1"])
            self.assertEqual(embed.call_count, 1)
            self.assertEqual(retrieve.call_args.kwargs["embedded"], EMBEDDED)

            hit_events, second = await self.collect(
                graph, TurnInput(query="What is the evidence?")
            )
            self.assertEqual(second.cache_outcome.status, "hit")
            self.assertEqual(second.cache_outcome.write_status, "skipped")
            self.assertIsNone(second.cache_outcome.skip_reason)
            self.assertGreaterEqual(second.cache_outcome.score, 0.985)
            self.assertEqual(second.answer, first.answer)
            self.assertEqual(
                [source.model_dump() for source in second.sources],
                [source.model_dump() for source in first.sources],
            )
            self.assertEqual(retrieve.call_count, 1)
            self.assertEqual(self.rerank_mock.await_count, 1)
            self.assertEqual(embed.call_count, 2)
            self.assertEqual(
                hit_events,
                [
                    SourcesEvent(
                        data=[
                            source.model_dump(mode="json")
                            for source in second.sources
                        ]
                    ),
                    TokenEvent(data={"text": first.answer}),
                ],
            )

        for label, extra in [
            (
                "history",
                {
                    "history": [
                        {"id": 1, "role": "user", "content": "Earlier"}
                    ]
                },
            ),
            ("summary", {"summary": "Earlier conversation"}),
        ]:
            with self.subTest(label=label):
                llm = ToolChatModel(
                    responses=[search(), AIMessage(content=f"{label} [1].")]
                )
                graph = self.graph(llm, use_cache=True)
                with (
                    patch(
                        "app.graph.rag_graph.embed_query", return_value=EMBEDDED
                    ) as embed,
                    patch(
                        "app.graph.rag_graph.retrieve_top_k",
                        side_effect=[copy.deepcopy(CHUNKS)],
                    ) as retrieve,
                ):
                    result = await graph.run_turn(
                        TurnInput(query=f"{label} question", **extra)
                    )
                self.assertEqual(result.answer, f"{label} [1].")
                self.assertEqual(result.cache_outcome.status, "skipped")
                self.assertEqual(result.cache_outcome.skip_reason, "follow_up")
                self.assertEqual(result.cache_outcome.write_status, "skipped")
                self.assertIsNone(result.cache_outcome.score)
                embed.assert_not_called()
                self.assertIsNone(retrieve.call_args.kwargs["embedded"])

    async def test_cache_disabled_and_error_outcomes(self):
        llm = ToolChatModel(
            responses=[search(), AIMessage(content="Disabled [1].")]
        )
        with (
            patch(
                "app.graph.rag_graph.embed_query", return_value=EMBEDDED
            ) as embed,
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS)],
            ),
        ):
            _, result = await self.collect(
                self.graph(llm, use_cache=False), TurnInput(query="disabled q")
            )
        self.assertEqual(result.answer, "Disabled [1].")
        self.assertEqual(result.cache_outcome.status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "disabled")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertIsNone(result.cache_outcome.score)
        embed.assert_not_called()

        llm = ToolChatModel(
            responses=[search(), AIMessage(content="No write [1].")]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS)],
            ),
            patch.object(self.cache, "write") as cache_write,
        ):
            _, result = await self.collect(
                self.graph(llm, use_cache=True, cache_write_enabled=False),
                TurnInput(query="write disabled q"),
            )
        self.assertEqual(result.cache_outcome.status, "miss")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "writes_disabled")
        cache_write.assert_not_awaited()

        llm = ToolChatModel(responses=[search(), AIMessage(content="Error [1].")])
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS)],
            ),
            patch.object(self.cache, "read", side_effect=RuntimeError("offline")),
            patch.object(self.cache, "write", side_effect=RuntimeError("offline")),
        ):
            _, result = await self.collect(
                self.graph(llm, use_cache=True), TurnInput(query="error q")
            )
        self.assertEqual(result.answer, "Error [1].")
        self.assertEqual(result.cache_outcome.status, "error")
        self.assertEqual(result.cache_outcome.write_status, "error")
        self.assertIsNone(result.cache_outcome.score)

    async def test_rerank_fallback_sets_flag_and_skips_cache_write(self):
        llm = ToolChatModel(responses=[search(), AIMessage(content="Fallback [1].")])
        self.rerank_mock.side_effect = RuntimeError("offline")
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS)],
            ),
        ):
            _, result = await self.collect(
                self.graph(llm, use_cache=True), TurnInput(query="fallback q")
            )
        self.assertTrue(result.rerank_fallback)
        self.assertFalse(result.image_fallback)
        self.assertEqual(result.cache_outcome.status, "miss")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "fallback")
        self.assertEqual(result.answer, "Fallback [1].")

    async def test_agent_directed_retrieval_limits_rejections_and_callbacks(self):
        captured_prompts = []
        captured_metadata = []

        class CapturePrompts(BaseCallbackHandler):
            def on_chat_model_start(self, serialized, messages, **kwargs):
                for batch in messages:
                    captured_prompts.extend(batch)
                captured_metadata.append(kwargs.get("metadata") or {})

        malformed = AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "retrieve",
                    "id": "invalid",
                    "args": "{",
                    "error": "Invalid JSON",
                }
            ],
        )
        self.llm = ToolChatModel(
            responses=[
                search("first query"),
                malformed,
                search("target query"),
                AIMessage(content="Final [1]."),
            ]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS), []],
            ) as retrieve,
        ):
            events, result = await self.collect(
                self.graph(use_cache=False),
                TurnInput(query="original question"),
                config={
                    "callbacks": [CapturePrompts()],
                    "metadata": {
                        "custom_key": "custom_value",
                        "langfuse_tags": ["eval"],
                    },
                },
            )

        self.assertEqual(result.answer, "Final [1].")
        self.assertEqual([source.chunk_id for source in result.sources], ["c1"])
        self.assertEqual(result.search_queries, ["first query", "target query"])
        self.assertEqual(result.rewritten_query, "target query")
        self.assertEqual(retrieve.call_count, 2)
        calls = [call.kwargs["query"] for call in retrieve.call_args_list]
        self.assertEqual(calls, ["first query", "target query"])
        self.assertGreaterEqual(len(captured_metadata), 4)
        self.assertTrue(
            any("Search request rejected" in str(message.content) for message in captured_prompts)
        )
        self.assertTrue(
            any("only one retrieve call per reply" in str(message.content) for message in captured_prompts)
        )
        self.assertTrue(all(meta.get("custom_key") == "custom_value" for meta in captured_metadata))
        self.assertTrue(all("eval" in meta.get("langfuse_tags", []) for meta in captured_metadata))
        self.assertEqual(
            [type(event) for event in events],
            [SourcesEvent, TokenEvent],
        )

    async def test_multiple_and_empty_retrieve_calls_are_rejected(self):
        multiple = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "retrieve",
                    "id": uuid4().hex,
                    "args": {"query": "first"},
                },
                {
                    "name": "retrieve",
                    "id": uuid4().hex,
                    "args": {"query": "second"},
                },
            ],
        )
        empty_query = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "retrieve",
                    "id": uuid4().hex,
                    "args": {"query": "   "},
                }
            ],
        )
        self.llm = ToolChatModel(
            responses=[multiple, empty_query, AIMessage(content="Ignored answer")]
        )
        with (
            patch(
                "app.graph.rag_graph.retrieve_top_k"
            ) as retrieve,
        ):
            events, result = await self.collect(
                self.graph(use_cache=False),
                TurnInput(query="rejected calls"),
            )

        retrieve.assert_not_called()
        self.assertEqual(result.answer, SEARCH_FAILED_ANSWER)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.search_queries, [])
        self.assertEqual(
            events,
            [SourcesEvent(data=[]), TokenEvent(data={"text": SEARCH_FAILED_ANSWER})],
        )

    async def test_no_evidence_distinctions(self):
        cases = [
            ([[]], NO_DOCS_ANSWER),
            ([RuntimeError("offline")], SEARCH_FAILED_ANSWER),
            ([RuntimeError("offline"), []], PARTIAL_SEARCH_ANSWER),
        ]
        for retrieve_outcomes, expected in cases:
            with self.subTest(expected=expected):
                count = len(retrieve_outcomes)
                self.llm = ToolChatModel(
                    responses=[
                        *(search(f"query {index}") for index in range(count)),
                        AIMessage(content="Unused model answer"),
                    ]
                )
                outcomes = [
                    copy.deepcopy(item) if isinstance(item, list) else item
                    for item in retrieve_outcomes
                ]
                with (
                    patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                    patch(
                        "app.graph.rag_graph.retrieve_top_k",
                        side_effect=outcomes,
                    ),
                ):
                    _, result = await self.collect(
                        self.graph(use_cache=False),
                        TurnInput(query="no evidence"),
                    )
                self.assertEqual(result.answer, expected)
                self.assertEqual(result.sources, [])

    async def test_streamed_answer_emits_incremental_tokens(self):
        self.llm = ChunkedToolChatModel(
            responses=[
                search("one"),
                search("two"),
                search("three"),
                AIMessage(content="Final answer."),
            ]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[
                    copy.deepcopy(CHUNKS),
                    copy.deepcopy(CHUNKS),
                    copy.deepcopy(CHUNKS),
                ],
            ),
        ):
            events, result = await self.collect(
                self.graph(use_cache=False), TurnInput(query="streamed")
            )

        self.assertEqual(result.answer, "Final answer.")
        tokens = [event for event in events if isinstance(event, TokenEvent)]
        self.assertGreater(len(tokens), 1)
        self.assertEqual("".join(event.data["text"] for event in tokens), "Final answer.")
        source_events = [event for event in events if isinstance(event, SourcesEvent)]
        self.assertEqual(len(source_events), 1)
        self.assertEqual(
            events[0],
            SourcesEvent(
                data=[source.model_dump(mode="json") for source in result.sources]
            ),
        )
        self.assertEqual(len(result.sources), 1)

    async def test_generation_failures_raise_typed_error(self):
        self.llm = ToolChatModel(responses=[AIMessage(content="   ")])
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
        ):
            with self.assertRaisesRegex(GenerationError, "empty answer"):
                await self.graph(use_cache=False).run_turn(
                    TurnInput(query="empty answer")
                )
        retrieve.assert_not_called()

        failing = ScriptedImageChatModel(
            api_key="test",
            model="test",
            responses=[RuntimeError("provider down")],
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch("app.graph.rag_graph.retrieve_top_k", side_effect=[]),
        ):
            with self.assertRaisesRegex(GenerationError, "provider down"):
                await self.graph(failing, use_cache=False, use_images=True).run_turn(
                    TurnInput(query="model failure")
                )

        self.llm = ToolChatModel(
            responses=[
                search("one"),
                search("two"),
                search("three"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "retrieve",
                            "id": uuid4().hex,
                            "args": {"query": "four"},
                        }
                    ],
                ),
            ]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[
                    copy.deepcopy(CHUNKS),
                    copy.deepcopy(CHUNKS),
                    copy.deepcopy(CHUNKS),
                ],
            ) as retrieve,
        ):
            with self.assertRaisesRegex(
                GenerationError, "tool after the search limit"
            ):
                await self.graph(use_cache=False).run_turn(
                    TurnInput(query="tool after budget")
                )
        self.assertEqual(retrieve.call_count, 3)

    async def test_tool_request_after_budget_is_not_swallowed_by_image_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                chunk(
                    "c1",
                    "p1",
                    "Evidence with figure",
                    payload={
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                )
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("one"),
                    search("two"),
                    search("three"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "retrieve",
                                "id": uuid4().hex,
                                "args": {"query": "four"},
                            }
                        ],
                    ),
                    {"chunks": ["Text-only retry must not run."]},
                ],
            )
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=[
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                    ],
                ) as retrieve,
            ):
                with self.assertRaisesRegex(
                    GenerationError, "tool after the search limit"
                ):
                    await self.graph(
                        llm, use_cache=False, use_images=True
                    ).run_turn(TurnInput(query="tool after budget with images"))
        self.assertEqual(retrieve.call_count, 3)

    async def test_public_graph_construction_is_facade_only(self):
        facade = self.graph(self.llm, use_cache=False)
        self.assertIsInstance(facade, RagGraph)
        self.assertIsInstance(facade, TurnRunner)
        self.assertFalse(hasattr(facade, "ainvoke"))
        self.assertFalse(hasattr(facade, "astream"))
        self.assertFalse(hasattr(rag_graph_module, "build_legacy_rag_graph"))
        self.assertFalse(hasattr(rag_graph_module, "RetrievalError"))
        self.assertFalse(hasattr(rag_graph_module, "CompiledStateGraph"))

    async def test_streamed_answer_with_images_and_non_streamed_cache_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                chunk(
                    "c1",
                    "p1",
                    "Evidence with figure",
                    payload={
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                )
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("one"),
                    search("two"),
                    search("three"),
                    {"chunks": ["Final ", "with image."]},
                ],
            )
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=[
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                    ],
                ),
            ):
                events, result = await self.collect(
                    self.graph(llm, use_cache=False, use_images=True), TurnInput(query="images")
                )

        self.assertEqual(result.answer, "Final with image.")
        self.assertFalse(result.image_fallback)
        self.assertEqual(
            [image.model_dump() for image in result.sources[0].images],
            [{"path": "figures/fig1.png", "n": 1}],
        )
        first_sources = [
            source.model_dump(mode="json") for source in result.sources
        ]
        for source in first_sources:
            source["images"] = []
        final_sources = [source.model_dump(mode="json") for source in result.sources]
        self.assertEqual(
            events,
            [
                SourcesEvent(data=first_sources),
                TokenEvent(data={"text": "Final "}),
                TokenEvent(data={"text": "with image."}),
                SourcesEvent(data=final_sources),
            ],
        )
        self.assertEqual(
            events[-1].data[0]["images"],
            [{"path": "figures/fig1.png", "n": 1}],
        )

    async def test_cache_hit_with_images_matches_non_streamed_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                chunk(
                    "c1",
                    "p1",
                    "Evidence with figure",
                    payload={
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                )
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("question"),
                    AIMessage(content="Image answer [1]."),
                    search("question"),
                    AIMessage(content="Unused second answer"),
                ],
            )
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=lambda **kw: copy.deepcopy(image_chunks),
                ) as retrieve,
            ):
                events, result = await self.collect(
                    self.graph(llm, use_cache=True, use_images=True), TurnInput(query="Same question")
                )
                self.assertEqual(result.cache_outcome.status, "miss")
                self.assertEqual(
                    events,
                    [
                        SourcesEvent(
                            data=[
                                source.model_dump(mode="json")
                                for source in result.sources
                            ]
                        ),
                        TokenEvent(data={"text": "Image answer [1]."}),
                    ],
                )
                self.assertEqual(
                    result.sources[0].images[0].model_dump(),
                    {"path": "figures/fig1.png", "n": 1},
                )
                hit_events, hit = await self.collect(
                    self.graph(llm, use_cache=True, use_images=True),
                    TurnInput(query="Same question"),
                )
                self.assertEqual(hit.cache_outcome.status, "hit")
                self.assertEqual(hit.cache_outcome.write_status, "skipped")
                self.assertEqual(retrieve.call_count, 1)
                self.assertEqual(
                    hit_events,
                    [
                        SourcesEvent(
                            data=[
                                source.model_dump(mode="json")
                                for source in hit.sources
                            ]
                        ),
                        TokenEvent(data={"text": "Image answer [1]."}),
                    ],
                )
                self.assertEqual(
                    hit.sources[0].images[0].model_dump(),
                    {"path": "figures/fig1.png", "n": 1},
                )

    async def test_image_fallback_after_streamed_text_resets_before_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                chunk(
                    "c1",
                    "p1",
                    "Evidence with figure",
                    payload={
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                )
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("one"),
                    search("two"),
                    search("three"),
                    {"chunks": ["Partial "], "error": RuntimeError("vision failed")},
                    {"chunks": ["Recovered ", "answer."]},
                ],
            )
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=[
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                    ],
                ),
            ):
                events, result = await self.collect(
                    self.graph(llm, use_cache=False, use_images=True), TurnInput(query="fallback")
                )

        self.assertEqual(result.answer, "Recovered answer.")
        self.assertTrue(result.image_fallback)
        self.assertEqual(
            [image.model_dump() for image in result.sources[0].images], []
        )
        self.assertEqual(
            events,
            [
                SourcesEvent(
                    data=[source.model_dump(mode="json") for source in result.sources]
                ),
                TokenEvent(data={"text": "Partial "}),
                ResetEvent(data={}),
                TokenEvent(data={"text": "Recovered "}),
                TokenEvent(data={"text": "answer."}),
            ],
        )

    async def test_image_fallback_before_streamed_text_emits_no_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                chunk(
                    "c1",
                    "p1",
                    "Evidence with figure",
                    payload={
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                )
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("one"),
                    search("two"),
                    search("three"),
                    {"chunks": [], "error": RuntimeError("vision failed early")},
                    {"chunks": ["Recovered ", "answer."]},
                ],
            )
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=[
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                        copy.deepcopy(image_chunks),
                    ],
                ),
            ):
                events, result = await self.collect(
                    self.graph(llm, use_cache=False, use_images=True), TurnInput(query="fallback early")
                )

        self.assertEqual(result.answer, "Recovered answer.")
        self.assertTrue(result.image_fallback)
        self.assertEqual(
            [image.model_dump() for image in result.sources[0].images], []
        )
        self.assertFalse(any(isinstance(event, ResetEvent) for event in events))
        self.assertEqual(
            events,
            [
                SourcesEvent(
                    data=[source.model_dump(mode="json") for source in result.sources]
                ),
                TokenEvent(data={"text": "Recovered "}),
                TokenEvent(data={"text": "answer."}),
            ],
        )


if __name__ == "__main__":
    unittest.main()
