"""Tests for semantic caching, tool-loop retrieval, and image answer streaming."""

import asyncio
import copy
import math
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from qdrant_client.http.models import QueryResponse

from app.graph.rag_graph import (
    NO_DOCS_ANSWER,
    PARTIAL_SEARCH_ANSWER,
    SEARCH_FAILED_ANSWER,
)
from app.graph.turn import (
    ResetEvent,
    Source,
    SourceImage,
    SourcesEvent,
    TokenEvent,
    TurnInput,
)
from app.services.retrieve_from_qdrant import QueryEmbedder, retrieve_top_k
from app.services.semantic_cache import (
    CacheOptions,
    SemanticCache,
    validate_payload,
    write_skip_reason,
)
from tests.helpers import (
    CHUNKS,
    EMBEDDED,
    VECTOR,
    CapturePrompts,
    ScriptedImageChatModel,
    ToolChatModel,
    search,
)

QUERY = "What is the evidence?"


def turn_input(query=QUERY, *, top_k=5, **kwargs):
    return TurnInput(query=query, top_k=top_k, **kwargs)


async def test_miss_hit_followup(turn_graph):
    turn_graph.llm = ToolChatModel(
        responses=[search(), AIMessage(content="Supported answer [1].")]
    )
    graph = turn_graph.graph(use_cache=True)
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED) as embed,
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=lambda **kw: copy.deepcopy(CHUNKS),
        ) as retrieve,
    ):
        first = await graph.run_turn(turn_input())
        assert (
            first.cache_outcome.status,
            first.cache_outcome.write_status,
        ) == ("miss", "written")
        assert first.cache_outcome.skip_reason is None
        assert first.answer == "Supported answer [1]."
        assert [source.chunk_id for source in first.sources] == ["c1"]
        assert isinstance(first.sources[0], Source)
        assert first.sources[0].paper_id == "p1"
        assert first.sources[0].text == "Evidence"
        assert first.sources[0].score == 0.9
        assert first.sources[0].images == []
        assert embed.call_count == 1
        assert retrieve.call_args.kwargs["embedded"] == EMBEDDED
        second = await graph.run_turn(turn_input())
        assert second.cache_outcome.status == "hit"
        assert second.cache_outcome.write_status == "skipped"
        assert second.cache_outcome.score >= turn_graph.cache.options.threshold
        assert second.answer == first.answer
        assert (
            [source.model_dump() for source in second.sources]
            == [source.model_dump() for source in first.sources]
        )
        assert retrieve.call_count == 1
        turn_graph.rerank_mock.assert_awaited_once()
        for label, extra in [
            (
                "history",
                {"history": [{"role": "user", "content": "Earlier"}]},
            ),
            ("summary", {"summary": "Earlier conversation"}),
        ]:
            result = await graph.run_turn(turn_input(**extra))
            assert result.cache_outcome.status == "skipped"
            assert result.cache_outcome.skip_reason == "follow_up"
            assert result.cache_outcome.write_status == "skipped"
            assert result.cache_outcome.score is None
            assert retrieve.call_args.kwargs["embedded"] is None
        assert embed.call_count == 2


async def test_configuration_changes_do_not_hit(turn_graph):
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=lambda **kw: copy.deepcopy(CHUNKS),
        ),
    ):
        first = await turn_graph.graph(use_cache=True).run_turn(turn_input())
        assert first.cache_outcome.status == "miss"
        turn_graph.reranker.model = "different-reranker"
        reranked = await turn_graph.graph(use_cache=True).run_turn(turn_input())
        assert reranked.cache_outcome.status == "miss"
        different_top_k = await turn_graph.graph(use_cache=True).run_turn(
            turn_input(top_k=1)
        )
        assert different_top_k.cache_outcome.status == "miss"


async def test_disabled_and_failures(turn_graph):
    turn_graph.llm = ToolChatModel(
        responses=[search(), AIMessage(content="Supported answer [1].")]
    )
    with (
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            return_value=copy.deepcopy(CHUNKS),
        ),
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED) as embed,
    ):
        result = await turn_graph.graph(use_cache=False).run_turn(turn_input())
        assert result.cache_outcome.status == "skipped"
        assert result.cache_outcome.skip_reason == "disabled"
        assert result.cache_outcome.write_status == "skipped"
        embed.assert_not_called()
        with (
            patch.object(
                turn_graph.cache, "read", side_effect=RuntimeError("offline")
            ),
            patch.object(
                turn_graph.cache, "write", side_effect=RuntimeError("offline")
            ),
        ):
            result = await turn_graph.graph(use_cache=True).run_turn(turn_input())
        assert (
            result.cache_outcome.status,
            result.cache_outcome.write_status,
        ) == ("error", "error")
        assert result.answer == "Supported answer [1]."


async def test_expiry_scope_threshold_cleanup(turn_graph):
    state = {
        "query": QUERY,
        "top_k": 5,
        "answer": "Answer",
        "chunks": CHUNKS,
        "images_used": [],
    }
    with patch("app.services.semantic_cache.time.time", return_value=100):
        await turn_graph.cache.write(VECTOR, "v1", state)
        assert await turn_graph.cache.read(VECTOR, "v1", 5) is not None
        threshold = turn_graph.cache.options.threshold
        for similarity, expected in [
            (threshold - 0.001, False),
            (threshold + 0.001, True),
        ]:
            vector = [similarity, math.sqrt(1 - similarity**2)] + [0.0] * 1022
            assert (
                await turn_graph.cache.read(vector, "v1", 5) is not None
            ) == expected
        assert await turn_graph.cache.read(VECTOR, "v2", 5) is None
        assert await turn_graph.cache.read(VECTOR, "v1", 3) is None
        assert (
            await turn_graph.cache.read([0.0, 1.0] + [0.0] * 1022, "v1", 5)
            is None
        )
    with patch(
        "app.services.semantic_cache.time.time",
        return_value=100 + turn_graph.cache.options.ttl_seconds,
    ):
        assert await turn_graph.cache.read(VECTOR, "v1", 5) is None
        await turn_graph.cache.cleanup()
    assert (
        turn_graph.client.count(turn_graph.cache.options.collection).count == 0
    )


async def test_invalid_payload_and_rerank_fallback(turn_graph):
    hit = SimpleNamespace(score=0.99, payload={"answer": "broken"})
    with (
        patch.object(turn_graph.cache, "read", return_value=hit),
        patch.object(
            turn_graph.cache, "write", new_callable=AsyncMock
        ) as write,
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k", return_value=copy.deepcopy(CHUNKS)
        ),
        patch.object(
            turn_graph.reranker, "rerank", side_effect=RuntimeError("offline")
        ),
    ):
        result = await turn_graph.graph(use_cache=True).run_turn(turn_input())
        assert result.cache_outcome.status == "miss"
        assert result.cache_outcome.skip_reason == "fallback"
        assert result.cache_outcome.score == 0.99
        write.assert_not_called()


async def test_no_docs_and_abstention(turn_graph):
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
        turn_graph.llm = ToolChatModel(
            responses=[search(), AIMessage(content=answer)]
        )
        with (
            patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=[copy.deepcopy(hits)],
            ),
            patch.object(
                turn_graph.cache, "write", new_callable=AsyncMock
            ) as write,
        ):
            result = await turn_graph.graph(use_cache=True).run_turn(turn_input())
            assert result.cache_outcome.write_status == "skipped"
            assert result.cache_outcome.skip_reason == expected_reason
            assert result.answer == expected
            write.assert_not_called()


async def test_direct_reply_has_no_retrieval_or_cache_write(turn_graph):
    turn_graph.llm = ToolChatModel(responses=[AIMessage(content="Hello!")])
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
        patch.object(
            turn_graph.cache, "write", new_callable=AsyncMock
        ) as write,
    ):
        result = await turn_graph.graph(use_cache=True).run_turn(
            turn_input(query="Hi")
        )
    assert result.answer == "Hello!"
    assert result.sources == []
    assert result.cache_outcome.status == "miss"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.skip_reason == "no_chunks"
    retrieve.assert_not_called()
    write.assert_not_called()


async def test_rejected_tool_requests_consume_attempts_and_preserve_evidence(
    turn_graph,
):
    multiple = AIMessage(
        content="",
        tool_calls=[
            *search("first extra query").tool_calls,
            *search("second extra query").tool_calls,
        ],
    )
    malformed = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "retrieve",
                "id": "invalid",
                "args": "{",
                "error": "Invalid JSON",
            },
        ],
    )
    for rejected in [search(" "), multiple, malformed]:
        turn_graph.llm = ToolChatModel(
            responses=[
                search("broad"),
                rejected,
                search("target"),
                AIMessage(content="Final [1]."),
            ]
        )
        captured = CapturePrompts()
        with patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[copy.deepcopy(CHUNKS), []],
        ) as retrieve:
            result = await turn_graph.graph(use_cache=False).run_turn(
                turn_input(),
                config={"callbacks": [captured]},
            )
        assert [source.chunk_id for source in result.sources] == [
            chunk["chunk_id"] for chunk in CHUNKS
        ]
        assert result.answer == "Final [1]."
        assert result.search_queries == ["broad", "target"]
        assert result.rewritten_query == "target"
        assert retrieve.call_count == 2
        messages = [message for batch in captured.prompts for message in batch]
        contents = [str(message.content) for message in messages]
        rejection_messages = [
            content
            for content in contents
            if "Search request rejected" in content
        ]
        assert rejection_messages
        assert any(
            "Searches remaining: 1" in content
            for content in rejection_messages
        )
        assert any("Evidence" in content for content in contents)


async def test_sequential_searches_keep_queries_and_results_in_model_context(
    turn_graph,
):
    calls_seen_by_model = []

    # CapturePrompts records the prompts; this subclass also notes the
    # retrieve-call count seen at each model start.
    class CapturePromptOrder(CapturePrompts):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            super().on_chat_model_start(serialized, messages, **kwargs)
            calls_seen_by_model.append(retrieve.call_count)

    capture = CapturePromptOrder()
    turn_graph.llm = ToolChatModel(
        responses=[
            search("broad query"),
            search("refined query", paper_id="p1"),
            search("last query"),
            AIMessage(content="Final [1] [2]."),
        ]
    )
    target = {**CHUNKS[0], "chunk_id": "c2", "text": "More evidence"}
    with patch(
        "app.graph.rag_graph.retrieve_top_k",
        side_effect=[
            copy.deepcopy(CHUNKS),
            [target, copy.deepcopy(CHUNKS[0])],
            RuntimeError("offline"),
        ],
    ) as retrieve:
        result = await turn_graph.graph(use_cache=False).run_turn(
            turn_input(),
            config={"callbacks": [capture]},
        )
    prompts = capture.prompts
    assert calls_seen_by_model == [0, 1, 2, 3]
    assert retrieve.call_count == 3
    calls = [call.kwargs for call in retrieve.call_args_list]
    assert [call["query"] for call in calls] == [
        "broad query",
        "refined query",
        "last query",
    ]
    assert calls[1]["query_filter"].must[0].match.value == "p1"
    assert result.answer == "Final [1] [2]."
    assert result.search_queries == [
        "broad query",
        "refined query",
        "last query",
    ]
    assert result.rewritten_query == "last query"
    assert [source.chunk_id for source in result.sources] == ["c1", "c2"]
    assert "only one retrieve call per reply" in prompts[0][0].text
    assert "Searches remaining: 2" in prompts[1][-1].content
    assert "Evidence" in prompts[1][1].content
    assert "More evidence" in prompts[2][1].content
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
    assert len(first_tool_results) == 1
    assert first_tool_results[0].text.startswith(expected_first)
    assert "Searches remaining: 2" in first_tool_results[0].content
    second_tool_results = [
        message for message in prompts[2] if isinstance(message, ToolMessage)
    ]
    assert len(second_tool_results) == 2
    assert second_tool_results[0].text.startswith(expected_first)
    assert second_tool_results[1].text.startswith(expected_second)
    assert "Searches remaining: 1" in second_tool_results[1].content
    assert (
        prompts[-1][-1].content
        == "Search attempts:\n"
        + "\n\n".join([expected_first, expected_second, expected_third])
    )


async def test_no_evidence_distinguishes_mixed_search_outcomes(turn_graph):
    for outcomes in [
        [RuntimeError("offline"), []],
        [[], RuntimeError("offline")],
        [[], RuntimeError("offline"), []],
    ]:
        turn_graph.llm = ToolChatModel(
            responses=[
                *(search(f"query {index}") for index in range(len(outcomes))),
                AIMessage(content="Unused"),
            ]
        )
        with patch(
            "app.graph.rag_graph.retrieve_top_k", side_effect=outcomes
        ):
            result = await turn_graph.graph(use_cache=False).run_turn(
                turn_input()
            )
        assert result.answer == PARTIAL_SEARCH_ANSWER
        assert result.sources == []


async def test_search_failure_prevents_cache_write_and_later_request_retries(
    turn_graph,
):
    target = {
        **CHUNKS[0],
        "chunk_id": "c2",
        "paper_id": "p2",
        "text": "Target evidence",
    }
    turn_graph.llm = ToolChatModel(
        responses=[
            search("broad"),
            search("target"),
            AIMessage(content="General answer [1]."),
            search("target"),
            AIMessage(content="Target answer [1]."),
        ]
    )
    graph = turn_graph.graph(use_cache=True)
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[
                copy.deepcopy(CHUNKS),
                RuntimeError("offline"),
                [target],
            ],
        ) as retrieve,
    ):
        first = await graph.run_turn(turn_input())
        second = await graph.run_turn(turn_input())
        third = await graph.run_turn(turn_input())
    assert first.cache_outcome.skip_reason == "retrieval_failed"
    assert first.cache_outcome.write_status == "skipped"
    assert first.answer == "General answer [1]."
    assert second.cache_outcome.status == "miss"
    assert second.cache_outcome.write_status == "written"
    assert third.cache_outcome.status == "hit"
    assert third.cache_outcome.write_status == "skipped"
    assert third.answer == "Target answer [1]."
    assert [source.chunk_id for source in third.sources] == ["c2"]
    assert retrieve.call_count == 3


async def test_tool_loop_keeps_sources_and_streams_only_final_answer(
    turn_graph,
):
    second_chunk = {**CHUNKS[0], "chunk_id": "c2", "text": "More evidence"}
    turn_graph.llm = ToolChatModel(
        responses=[
            search("first", paper_id="p1", has_picture=True),
            search("second", has_picture=False),
            search("third"),
            AIMessage(content="Final [1] and [2]."),
        ]
    )
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[
                copy.deepcopy(CHUNKS),
                RuntimeError("offline"),
                [
                    *copy.deepcopy(CHUNKS),
                    second_chunk,
                ],
            ],
        ) as retrieve,
    ):
        events, result = await turn_graph.collect(
            turn_graph.graph(use_cache=True),
            turn_input(),
            config={"callbacks": [BaseCallbackHandler()]},
        )
    assert result.answer == "Final [1] and [2]."
    assert [source.chunk_id for source in result.sources] == ["c1", "c2"]
    assert [event.name for event in events] == ["sources", "token"]
    assert events[0].data == [
        source.model_dump(mode="json") for source in result.sources
    ]
    assert events[1].data["text"] == result.answer
    calls = [call.kwargs for call in retrieve.call_args_list]
    assert [call["query"] for call in calls] == ["first", "second", "third"]
    assert all(call["embedded"] is None for call in calls)
    assert [
        (part.key, part.match.value)
        for part in calls[0]["query_filter"].must
    ] == [("paper_id", "p1"), ("has_picture", True)]
    assert calls[1]["query_filter"].must[0].match.value is False
    assert calls[2]["query_filter"] is None
    assert [
        call.kwargs["top_n"] for call in turn_graph.rerank_mock.await_args_list
    ] == [5, 5]


async def test_timeout_and_cancellation(turn_graph):
    cache = SemanticCache(
        turn_graph.client, CacheOptions(timeout_seconds=0.01)
    )
    with pytest.raises(TimeoutError):
        await cache._call(lambda: time.sleep(0.1))
    task = asyncio.create_task(cache.cleanup_loop())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_image_validation_and_exclusions():
    payload = {
        "answer": "Answer [1]",
        "chunks": CHUNKS,
        "images_used": [
            {"chunk_id": "c1", "paper_id": "p1", "n": 1, "path": "figure.png"}
        ],
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with pytest.raises(ValueError):
            validate_payload(payload, root)
        (root / "figure.png").touch()
        assert (
            validate_payload(payload, root)["images_used"]
            == payload["images_used"]
        )
        payload["images_used"][0]["path"] = "../outside.png"
        with pytest.raises(ValueError):
            validate_payload(payload, root)
    for extra in [
        {"image_fallback": True},
        {"rerank_fallback": True},
        {"answer": ""},
        {"answer": "I don’t know."},
        {"chunks": []},
    ]:
        assert (
            write_skip_reason({"answer": "Answer", "chunks": CHUNKS, **extra})
            is not None
        )


async def test_cache_hit_streams_canonical_sources_and_single_token(
    turn_graph,
):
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
        graph = turn_graph.graph(llm, use_cache=True, use_images=True)
        with (
            patch(
                "app.graph.rag_graph.embed_query", return_value=EMBEDDED
            ) as embed,
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=lambda **kw: copy.deepcopy(image_chunks),
            ) as retrieve,
        ):
            seed_events, seed = await turn_graph.collect(
                graph, turn_input(query="image question")
            )
            assert seed.cache_outcome.status == "miss"
            assert seed.cache_outcome.write_status == "written"
            assert [
                image.model_dump() for image in seed.sources[0].images
            ] == [{"path": "figures/fig1.png", "n": 1}]
            hit_events, hit = await turn_graph.collect(
                graph, turn_input(query="image question")
            )
    assert hit.cache_outcome.status == "hit"
    assert hit.cache_outcome.write_status == "skipped"
    assert hit.answer == "Image answer [1]."
    assert hit.answer == seed.answer
    assert isinstance(hit.sources[0], Source)
    assert [source.model_dump() for source in hit.sources] == [
        source.model_dump() for source in seed.sources
    ]
    assert hit.sources[0].images == [
        SourceImage(path="figures/fig1.png", n=1)
    ]
    assert hit_events == [
        SourcesEvent(
            data=[
                source.model_dump(mode="json") for source in hit.sources
            ]
        ),
        TokenEvent(data={"text": "Image answer [1]."}),
    ]
    assert [event.name for event in seed_events] == ["sources", "token"]
    retrieve.assert_called_once()
    assert embed.call_count == 2


async def test_streamed_answer_with_images_emits_sources_with_figures(
    turn_graph,
):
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=False, use_images=True),
                turn_input(query="images"),
            )
    assert result.answer == "Final with image."
    assert not result.image_fallback
    assert [image.model_dump() for image in result.sources[0].images] == [
        {"path": "figures/fig1.png", "n": 1}
    ]
    first_sources = [
        source.model_dump(mode="json") for source in result.sources
    ]
    for source in first_sources:
        source["images"] = []
    final_sources = [
        source.model_dump(mode="json") for source in result.sources
    ]
    assert events == [
        SourcesEvent(data=first_sources),
        TokenEvent(data={"text": "Final "}),
        TokenEvent(data={"text": "with image."}),
        SourcesEvent(data=final_sources),
    ]


async def test_image_fallback_after_streamed_text_resets_before_retry(
    turn_graph,
):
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
                {
                    "chunks": ["Partial "],
                    "error": RuntimeError("vision failed"),
                },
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=False, use_images=True),
                turn_input(query="fallback"),
            )
    assert result.answer == "Recovered answer."
    assert result.image_fallback
    assert result.sources[0].images == []
    final_sources = [
        source.model_dump(mode="json") for source in result.sources
    ]
    assert events == [
        SourcesEvent(data=final_sources),
        TokenEvent(data={"text": "Partial "}),
        ResetEvent(data={}),
        TokenEvent(data={"text": "Recovered "}),
        TokenEvent(data={"text": "answer."}),
    ]


async def test_image_fallback_before_streamed_text_emits_no_reset(
    turn_graph,
):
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
                {
                    "chunks": [],
                    "error": RuntimeError("vision failed early"),
                },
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=False, use_images=True),
                turn_input(query="fallback early"),
            )
    assert result.answer == "Recovered answer."
    assert result.image_fallback
    assert result.sources[0].images == []
    final_sources = [
        source.model_dump(mode="json") for source in result.sources
    ]
    assert events == [
        SourcesEvent(data=final_sources),
        TokenEvent(data={"text": "Recovered "}),
        TokenEvent(data={"text": "answer."}),
    ]


def test_retrieval_embedding_reuse(turn_graph):
    with (
        patch.object(
            turn_graph.client,
            "query_points",
            return_value=QueryResponse(points=[]),
        ),
        patch("app.services.retrieve_from_qdrant.embed_query") as embed,
    ):
        retrieve_top_k(
            "query", turn_graph.client, QueryEmbedder(), embedded=EMBEDDED
        )
        embed.assert_not_called()
