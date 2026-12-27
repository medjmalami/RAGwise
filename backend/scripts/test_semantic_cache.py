"""Run from backend: PYTHONPATH=. .venv/bin/python scripts/test_semantic_cache.py."""

import asyncio
import copy
import math
import os
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, create_autospec, patch
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from pydantic import Field
from qdrant_client import QdrantClient
from qdrant_client.http.models import QueryResponse
from app.graph.rag_graph import (
    NO_DOCS_ANSWER,
    PARTIAL_SEARCH_ANSWER,
    SEARCH_FAILED_ANSWER,
    build_rag_graph,
)
from app.graph.turn import (
    ResetEvent,
    Source,
    SourceImage,
    SourcesEvent,
    TokenEvent,
    TurnInput,
    TurnResult,
)
from app.services.rerank import CohereReranker
from app.services.retrieve_from_qdrant import QueryEmbedder, retrieve_top_k
from app.services.semantic_cache import (
    CacheOptions,
    SemanticCache,
    validate_payload,
    write_skip_reason,
)
from app.services.vision_llm import PathImageChatOpenAI

QUERY = "What is the evidence?"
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


def turn_input(query=QUERY, *, top_k=5, **kwargs):
    return TurnInput(query=query, top_k=top_k, **kwargs)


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
            content = item.content if isinstance(item.content, str) else ""
            for position, character in enumerate(content):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=character,
                        chunk_position="last" if position == len(content) - 1 else None,
                    )
                )
            return
        for piece in item.get("chunks", []):
            yield AIMessageChunk(content=piece)
        error = item.get("error")
        if error is not None:
            raise error


def search(query=QUERY, **filters):
    return AIMessage(
        content="Provisional text that should never be sent to chat.",
        tool_calls=[
            {"name": "retrieve", "id": uuid4().hex, "args": {"query": query, **filters}}
        ],
    )


class CapturePrompts(BaseCallbackHandler):
    def __init__(self):
        self.prompts = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.prompts.extend(messages)


class CacheTests(unittest.IsolatedAsyncioTestCase):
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
            self.client, CacheOptions(collection="ragwise_cache_test_" + uuid4().hex)
        )
        await self.cache.initialize()
        reranker = create_autospec(CohereReranker, instance=True)
        reranker.model = "test"
        self.rerank_mock: AsyncMock = reranker.rerank
        self.rerank_mock.side_effect = lambda **kwargs: kwargs["chunks"]
        self.reranker: CohereReranker = reranker
        self.llm = ToolChatModel(responses=[search(), AIMessage(content="Supported answer [1].")])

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
                self.assertIn(type(item), (SourcesEvent, TokenEvent, ResetEvent))
                events.append(item)
        self.assertIsNotNone(result)
        return events, result

    async def test_miss_hit_followup(self):
        graph = self.graph(use_cache=True)
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED) as embed,
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=lambda **kw: copy.deepcopy(CHUNKS),
            ) as retrieve,
        ):
            first = await graph.run_turn(turn_input())
            self.assertEqual(
                (first.cache_outcome.status, first.cache_outcome.write_status),
                ("miss", "written"),
            )
            self.assertIsNone(first.cache_outcome.skip_reason)
            self.assertEqual(first.answer, "Supported answer [1].")
            self.assertEqual([source.chunk_id for source in first.sources], ["c1"])
            self.assertIsInstance(first.sources[0], Source)
            self.assertEqual(first.sources[0].paper_id, "p1")
            self.assertEqual(first.sources[0].text, "Evidence")
            self.assertEqual(first.sources[0].score, 0.9)
            self.assertEqual(first.sources[0].images, [])
            self.assertEqual(embed.call_count, 1)
            self.assertEqual(retrieve.call_args.kwargs["embedded"], EMBEDDED)
            second = await graph.run_turn(turn_input())
            self.assertEqual(second.cache_outcome.status, "hit")
            self.assertEqual(second.cache_outcome.write_status, "skipped")
            self.assertGreaterEqual(
                second.cache_outcome.score, self.cache.options.threshold
            )
            self.assertEqual(second.answer, first.answer)
            self.assertEqual(
                [source.model_dump() for source in second.sources],
                [source.model_dump() for source in first.sources],
            )
            self.assertEqual(retrieve.call_count, 1)
            self.rerank_mock.assert_awaited_once()
            for label, extra in [
                (
                    "history",
                    {"history": [{"role": "user", "content": "Earlier"}]},
                ),
                ("summary", {"summary": "Earlier conversation"}),
            ]:
                with self.subTest(label=label):
                    result = await graph.run_turn(turn_input(**extra))
                    self.assertEqual(result.cache_outcome.status, "skipped")
                    self.assertEqual(result.cache_outcome.skip_reason, "follow_up")
                    self.assertEqual(result.cache_outcome.write_status, "skipped")
                    self.assertIsNone(result.cache_outcome.score)
                    self.assertIsNone(retrieve.call_args.kwargs["embedded"])
            self.assertEqual(embed.call_count, 2)

    async def test_configuration_changes_do_not_hit(self):
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=lambda **kw: copy.deepcopy(CHUNKS),
            ),
        ):
            first = await self.graph(use_cache=True).run_turn(turn_input())
            self.assertEqual(first.cache_outcome.status, "miss")
            self.reranker.model = "different-reranker"
            reranked = await self.graph(use_cache=True).run_turn(turn_input())
            self.assertEqual(reranked.cache_outcome.status, "miss")
            different_top_k = await self.graph(use_cache=True).run_turn(
                turn_input(top_k=1)
            )
            self.assertEqual(different_top_k.cache_outcome.status, "miss")

    async def test_disabled_and_failures(self):
        with (
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                return_value=copy.deepcopy(CHUNKS),
            ),
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED) as embed,
        ):
            result = await self.graph(use_cache=False).run_turn(turn_input())
            self.assertEqual(result.cache_outcome.status, "skipped")
            self.assertEqual(result.cache_outcome.skip_reason, "disabled")
            self.assertEqual(result.cache_outcome.write_status, "skipped")
            embed.assert_not_called()
            with (
                patch.object(self.cache, "read", side_effect=RuntimeError("offline")),
                patch.object(self.cache, "write", side_effect=RuntimeError("offline")),
            ):
                result = await self.graph(use_cache=True).run_turn(turn_input())
            self.assertEqual(
                (result.cache_outcome.status, result.cache_outcome.write_status),
                ("error", "error"),
            )
            self.assertEqual(result.answer, "Supported answer [1].")

    async def test_expiry_scope_threshold_cleanup(self):
        state = {
            "query": QUERY,
            "top_k": 5,
            "answer": "Answer",
            "chunks": CHUNKS,
            "images_used": [],
        }
        with patch("app.services.semantic_cache.time.time", return_value=100):
            await self.cache.write(VECTOR, "v1", state)
            self.assertIsNotNone(await self.cache.read(VECTOR, "v1", 5))
            threshold = self.cache.options.threshold
            for similarity, expected in [
                (threshold - 0.001, False),
                (threshold + 0.001, True),
            ]:
                vector = [similarity, math.sqrt(1 - similarity**2)] + [0.0] * 1022
                self.assertEqual(
                    await self.cache.read(vector, "v1", 5) is not None, expected
                )
            self.assertIsNone(await self.cache.read(VECTOR, "v2", 5))
            self.assertIsNone(await self.cache.read(VECTOR, "v1", 3))
            self.assertIsNone(await self.cache.read([0.0, 1.0] + [0.0] * 1022, "v1", 5))
        with patch(
            "app.services.semantic_cache.time.time",
            return_value=100 + self.cache.options.ttl_seconds,
        ):
            self.assertIsNone(await self.cache.read(VECTOR, "v1", 5))
            await self.cache.cleanup()
        self.assertEqual(self.client.count(self.cache.options.collection).count, 0)

    async def test_invalid_payload_and_rerank_fallback(self):
        hit = SimpleNamespace(score=0.99, payload={"answer": "broken"})
        with (
            patch.object(self.cache, "read", return_value=hit),
            patch.object(self.cache, "write", new_callable=AsyncMock) as write,
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k", return_value=copy.deepcopy(CHUNKS)
            ),
            patch.object(self.reranker, "rerank", side_effect=RuntimeError("offline")),
        ):
            result = await self.graph(use_cache=True).run_turn(turn_input())
            self.assertEqual(result.cache_outcome.status, "miss")
            self.assertEqual(result.cache_outcome.skip_reason, "fallback")
            self.assertEqual(result.cache_outcome.score, 0.99)
            write.assert_not_called()

    async def test_no_docs_and_abstention(self):
        for hits, answer, expected, expected_reason in [
            ([], "unused", NO_DOCS_ANSWER, "no_chunks"),
            (RuntimeError("offline"), "unused", SEARCH_FAILED_ANSWER, "no_chunks"),
            (CHUNKS, "I don't know.", "I don't know.", "abstention"),
            (
                CHUNKS,
                "I cannot determine this from the context.",
                "I cannot determine this from the context.",
                "abstention",
            ),
        ]:
            with self.subTest(answer=expected):
                self.llm = ToolChatModel(responses=[search(), AIMessage(content=answer)])
                with (
                    patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
                    patch(
                        "app.graph.rag_graph.retrieve_top_k",
                        side_effect=[copy.deepcopy(hits)],
                    ),
                    patch.object(self.cache, "write", new_callable=AsyncMock) as write,
                ):
                    result = await self.graph(use_cache=True).run_turn(turn_input())
                    self.assertEqual(result.cache_outcome.write_status, "skipped")
                    self.assertEqual(result.cache_outcome.skip_reason, expected_reason)
                    self.assertEqual(result.answer, expected)
                    write.assert_not_called()

    async def test_direct_reply_has_no_retrieval_or_cache_write(self):
        self.llm = ToolChatModel(responses=[AIMessage(content="Hello!")])
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
            patch.object(self.cache, "write", new_callable=AsyncMock) as write,
        ):
            result = await self.graph(use_cache=True).run_turn(
                turn_input(query="Hi")
            )
        self.assertEqual(result.answer, "Hello!")
        self.assertEqual(result.sources, [])
        self.assertEqual(result.cache_outcome.status, "miss")
        self.assertEqual(result.cache_outcome.write_status, "skipped")
        self.assertEqual(result.cache_outcome.skip_reason, "no_chunks")
        retrieve.assert_not_called()
        write.assert_not_called()

    async def test_rejected_tool_requests_consume_attempts_and_preserve_evidence(self):
        multiple = AIMessage(content="", tool_calls=[
            *search("first extra query").tool_calls,
            *search("second extra query").tool_calls,
        ])
        malformed = AIMessage(content="", invalid_tool_calls=[
            {"name": "retrieve", "id": "invalid", "args": "{", "error": "Invalid JSON"},
        ])
        for rejected in [search(" "), multiple, malformed]:
            with self.subTest(rejected=rejected):
                self.llm = ToolChatModel(responses=[
                    search("broad"), rejected, search("target"),
                    AIMessage(content="Final [1]."),
                ])
                captured = CapturePrompts()
                with patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=[copy.deepcopy(CHUNKS), []],
                ) as retrieve:
                    result = await self.graph(use_cache=False).run_turn(
                        turn_input(),
                        config={"callbacks": [captured]},
                    )
                self.assertEqual(
                    [source.chunk_id for source in result.sources],
                    [chunk["chunk_id"] for chunk in CHUNKS],
                )
                self.assertEqual(result.answer, "Final [1].")
                self.assertEqual(result.search_queries, ["broad", "target"])
                self.assertEqual(result.rewritten_query, "target")
                self.assertEqual(retrieve.call_count, 2)
                messages = [
                    message
                    for batch in captured.prompts
                    for message in batch
                ]
                contents = [str(message.content) for message in messages]
                rejection_messages = [
                    content
                    for content in contents
                    if "Search request rejected" in content
                ]
                self.assertTrue(rejection_messages)
                self.assertTrue(
                    any("Searches remaining: 1" in content for content in rejection_messages)
                )
                self.assertTrue(any("Evidence" in content for content in contents))

    async def test_sequential_searches_keep_queries_and_results_in_model_context(self):
        prompts = []
        calls_seen_by_model = []

        class CapturePrompts(BaseCallbackHandler):
            def on_chat_model_start(self, serialized, messages, **kwargs):
                prompts.extend(messages)
                calls_seen_by_model.append(retrieve.call_count)

        self.llm = ToolChatModel(responses=[
            search("broad query"), search("refined query", paper_id="p1"),
            search("last query"), AIMessage(content="Final [1] [2]."),
        ])
        target = {**CHUNKS[0], "chunk_id": "c2", "text": "More evidence"}
        with patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[
                copy.deepcopy(CHUNKS),
                [target, copy.deepcopy(CHUNKS[0])],
                RuntimeError("offline"),
            ],
        ) as retrieve:
            result = await self.graph(use_cache=False).run_turn(
                turn_input(),
                config={"callbacks": [CapturePrompts()]},
            )
        self.assertEqual(calls_seen_by_model, [0, 1, 2, 3])
        self.assertEqual(retrieve.call_count, 3)
        calls = [call.kwargs for call in retrieve.call_args_list]
        self.assertEqual(
            [call["query"] for call in calls],
            ["broad query", "refined query", "last query"],
        )
        self.assertEqual(calls[1]["query_filter"].must[0].match.value, "p1")
        self.assertEqual(result.answer, "Final [1] [2].")
        self.assertEqual(result.search_queries, ["broad query", "refined query", "last query"])
        self.assertEqual(result.rewritten_query, "last query")
        self.assertEqual([source.chunk_id for source in result.sources], ["c1", "c2"])
        self.assertIn("only one retrieve call per reply", prompts[0][0].text)
        self.assertIn("Searches remaining: 2", prompts[1][-1].content)
        self.assertIn("Evidence", prompts[1][1].content)
        self.assertIn("More evidence", prompts[2][1].content)
        expected_first = (
            'Search inputs: {"query":"broad query"}\n'
            "Search returned passages [1] in the numbered context."
        )
        expected_second = (
            'Search inputs: {"query":"refined query","paper_id":"p1"}\n'
            "Search returned passages [2], [1] in the numbered context."
        )
        expected_third = (
            'Search inputs: {"query":"last query"}\n'
            "Search failed. Any evidence from earlier searches is still available."
        )
        first_tool_results = [
            message for message in prompts[1] if isinstance(message, ToolMessage)
        ]
        self.assertEqual(len(first_tool_results), 1)
        self.assertTrue(first_tool_results[0].text.startswith(expected_first))
        self.assertIn("Searches remaining: 2", first_tool_results[0].content)
        second_tool_results = [
            message for message in prompts[2] if isinstance(message, ToolMessage)
        ]
        self.assertEqual(len(second_tool_results), 2)
        self.assertTrue(second_tool_results[0].text.startswith(expected_first))
        self.assertTrue(second_tool_results[1].text.startswith(expected_second))
        self.assertIn("Searches remaining: 1", second_tool_results[1].content)
        self.assertEqual(
            prompts[-1][-1].content,
            "Search attempts:\n"
            + "\n\n".join([expected_first, expected_second, expected_third]),
        )

    async def test_no_evidence_distinguishes_mixed_search_outcomes(self):
        for outcomes in [
            [RuntimeError("offline"), []],
            [[], RuntimeError("offline")],
            [[], RuntimeError("offline"), []],
        ]:
            with self.subTest(outcomes=outcomes):
                self.llm = ToolChatModel(responses=[
                    *(search(f"query {index}") for index in range(len(outcomes))),
                    AIMessage(content="Unused"),
                ])
                with patch("app.graph.rag_graph.retrieve_top_k", side_effect=outcomes):
                    result = await self.graph(use_cache=False).run_turn(turn_input())
                self.assertEqual(result.answer, PARTIAL_SEARCH_ANSWER)
                self.assertEqual(result.sources, [])

    async def test_search_failure_prevents_cache_write_and_later_request_retries(self):
        target = {**CHUNKS[0], "chunk_id": "c2", "paper_id": "p2", "text": "Target evidence"}
        self.llm = ToolChatModel(responses=[
            search("broad"), search("target"), AIMessage(content="General answer [1]."),
            search("target"), AIMessage(content="Target answer [1]."),
        ])
        graph = self.graph(use_cache=True)
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS), RuntimeError("offline"), [target]],
            ) as retrieve,
        ):
            first = await graph.run_turn(turn_input())
            second = await graph.run_turn(turn_input())
            third = await graph.run_turn(turn_input())
        self.assertEqual(first.cache_outcome.skip_reason, "retrieval_failed")
        self.assertEqual(first.cache_outcome.write_status, "skipped")
        self.assertEqual(first.answer, "General answer [1].")
        self.assertEqual(second.cache_outcome.status, "miss")
        self.assertEqual(second.cache_outcome.write_status, "written")
        self.assertEqual(third.cache_outcome.status, "hit")
        self.assertEqual(third.cache_outcome.write_status, "skipped")
        self.assertEqual(third.answer, "Target answer [1].")
        self.assertEqual([source.chunk_id for source in third.sources], ["c2"])
        self.assertEqual(retrieve.call_count, 3)

    async def test_tool_loop_keeps_sources_and_streams_only_final_answer(self):
        second_chunk = {**CHUNKS[0], "chunk_id": "c2", "text": "More evidence"}
        self.llm = ToolChatModel(responses=[
            search("first", paper_id="p1", has_picture=True),
            search("second", has_picture=False),
            search("third"),
            AIMessage(content="Final [1] and [2]."),
        ])
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(CHUNKS), RuntimeError("offline"), [
                    *copy.deepcopy(CHUNKS), second_chunk,
                ]],
            ) as retrieve,
        ):
            events, result = await self.collect(
                self.graph(use_cache=True),
                turn_input(),
                config={"callbacks": [BaseCallbackHandler()]},
            )
        self.assertEqual(result.answer, "Final [1] and [2].")
        self.assertEqual([source.chunk_id for source in result.sources], ["c1", "c2"])
        self.assertEqual([event.name for event in events], ["sources", "token"])
        self.assertEqual(events[0].data, [source.model_dump(mode="json") for source in result.sources])
        self.assertEqual(events[1].data["text"], result.answer)
        calls = [call.kwargs for call in retrieve.call_args_list]
        self.assertEqual([call["query"] for call in calls], ["first", "second", "third"])
        self.assertTrue(all(call["embedded"] is None for call in calls))
        self.assertEqual(
            [(part.key, part.match.value) for part in calls[0]["query_filter"].must],
            [("paper_id", "p1"), ("has_picture", True)],
        )
        self.assertEqual(calls[1]["query_filter"].must[0].match.value, False)
        self.assertIsNone(calls[2]["query_filter"])
        self.assertEqual([call.kwargs["top_n"] for call in self.rerank_mock.await_args_list], [5, 5])

    async def test_timeout_and_cancellation(self):
        cache = SemanticCache(self.client, CacheOptions(timeout_seconds=0.01))
        with self.assertRaises(TimeoutError):
            await cache._call(lambda: time.sleep(0.1))
        task = asyncio.create_task(cache.cleanup_loop())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    def test_image_validation_and_exclusions(self):
        payload = {
            "answer": "Answer [1]",
            "chunks": CHUNKS,
            "images_used": [
                {"chunk_id": "c1", "paper_id": "p1", "n": 1, "path": "figure.png"}
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                validate_payload(payload, root)
            (root / "figure.png").touch()
            self.assertEqual(
                validate_payload(payload, root)["images_used"], payload["images_used"]
            )
            payload["images_used"][0]["path"] = "../outside.png"
            with self.assertRaises(ValueError):
                validate_payload(payload, root)
        for extra in [
            {"image_fallback": True},
            {"rerank_fallback": True},
            {"answer": ""},
            {"answer": "I don’t know."},
            {"chunks": []},
        ]:
            self.assertIsNotNone(
                write_skip_reason({"answer": "Answer", "chunks": CHUNKS, **extra})
            )

    async def test_cache_hit_streams_canonical_sources_and_single_token(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                {
                    **CHUNKS[0],
                    "payload": {
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                }
            ]
            llm = ScriptedImageChatModel(
                api_key="test",
                model="test",
                images_root=root,
                responses=[
                    search("image question"),
                    AIMessage(content="Image answer [1]."),
                    search("unused"),
                    AIMessage(content="Unused answer [1]."),
                ],
            )
            graph = self.graph(llm, use_cache=True, use_images=True)
            with (
                patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED) as embed,
                patch(
                    "app.graph.rag_graph.retrieve_top_k",
                    side_effect=lambda **kw: copy.deepcopy(image_chunks),
                ) as retrieve,
            ):
                seed_events, seed = await self.collect(
                    graph, turn_input(query="image question")
                )
                self.assertEqual(seed.cache_outcome.status, "miss")
                self.assertEqual(seed.cache_outcome.write_status, "written")
                self.assertEqual(
                    [image.model_dump() for image in seed.sources[0].images],
                    [{"path": "figures/fig1.png", "n": 1}],
                )
                hit_events, hit = await self.collect(
                    graph, turn_input(query="image question")
                )
        self.assertEqual(hit.cache_outcome.status, "hit")
        self.assertEqual(hit.cache_outcome.write_status, "skipped")
        self.assertEqual(hit.answer, "Image answer [1].")
        self.assertEqual(hit.answer, seed.answer)
        self.assertIsInstance(hit.sources[0], Source)
        self.assertEqual(
            [source.model_dump() for source in hit.sources],
            [source.model_dump() for source in seed.sources],
        )
        self.assertEqual(hit.sources[0].images, [SourceImage(path="figures/fig1.png", n=1)])
        self.assertEqual(
            hit_events,
            [
                SourcesEvent(
                    data=[source.model_dump(mode="json") for source in hit.sources]
                ),
                TokenEvent(data={"text": "Image answer [1]."}),
            ],
        )
        self.assertEqual([event.name for event in seed_events], ["sources", "token"])
        retrieve.assert_called_once()
        self.assertEqual(embed.call_count, 2)

    async def test_streamed_answer_with_images_emits_sources_with_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                {
                    **CHUNKS[0],
                    "payload": {
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                }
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
                    self.graph(llm, use_cache=False, use_images=True),
                    turn_input(query="images"),
                )
        self.assertEqual(result.answer, "Final with image.")
        self.assertFalse(result.image_fallback)
        self.assertEqual(
            [image.model_dump() for image in result.sources[0].images],
            [{"path": "figures/fig1.png", "n": 1}],
        )
        first_sources = [source.model_dump(mode="json") for source in result.sources]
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

    async def test_image_fallback_after_streamed_text_resets_before_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            (root / "figures" / "fig1.png").touch()
            image_chunks = [
                {
                    **CHUNKS[0],
                    "payload": {
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                }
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
                    self.graph(llm, use_cache=False, use_images=True),
                    turn_input(query="fallback"),
                )
        self.assertEqual(result.answer, "Recovered answer.")
        self.assertTrue(result.image_fallback)
        self.assertEqual(result.sources[0].images, [])
        final_sources = [source.model_dump(mode="json") for source in result.sources]
        self.assertEqual(
            events,
            [
                SourcesEvent(data=final_sources),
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
                {
                    **CHUNKS[0],
                    "payload": {
                        "has_picture": True,
                        "image_paths": ["figures/fig1.png"],
                    },
                }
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
                    self.graph(llm, use_cache=False, use_images=True),
                    turn_input(query="fallback early"),
                )
        self.assertEqual(result.answer, "Recovered answer.")
        self.assertTrue(result.image_fallback)
        self.assertEqual(result.sources[0].images, [])
        final_sources = [source.model_dump(mode="json") for source in result.sources]
        self.assertEqual(
            events,
            [
                SourcesEvent(data=final_sources),
                TokenEvent(data={"text": "Recovered "}),
                TokenEvent(data={"text": "answer."}),
            ],
        )

    def test_retrieval_embedding_reuse(self):
        with (
            patch.object(
                self.client, "query_points", return_value=QueryResponse(points=[])
            ),
            patch("app.services.retrieve_from_qdrant.embed_query") as embed,
        ):
            retrieve_top_k("query", self.client, QueryEmbedder(), embedded=EMBEDDED)
            embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
