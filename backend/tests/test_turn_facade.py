"""Focused checks for the typed turn contract and RAG graph facade."""

import copy
import tempfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import SecretStr, ValidationError

from app.graph import rag_graph as rag_graph_module
from app.graph import turn as turn_contract
from app.graph.rag_graph import (
    NO_DOCS_ANSWER,
    PARTIAL_SEARCH_ANSWER,
    SEARCH_FAILED_ANSWER,
    RagGraph,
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
from tests.helpers import (
    CHUNKS,
    EMBEDDED,
    CapturePrompts,
    ScriptedImageChatModel,
    ToolChatModel,
    search,
)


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


def test_turn_input_defaults_and_extra_fields_ignored():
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

    assert turn.query == "What is RAG?"
    assert turn.top_k == 5
    assert turn.summary is None
    assert len(turn.history) == 2
    assert isinstance(turn.history[0], HistoryMessage)
    assert turn.history[0].paper_ids == ["2401.00001"]
    assert turn.history[1].paper_ids is None

    overridden = TurnInput(query="q", summary="Earlier turns", top_k=2)
    assert overridden.top_k == 2
    assert overridden.summary == "Earlier turns"
    assert "summary" in TurnInput.model_fields
    assert "history_summary" not in TurnInput.model_fields


def test_canonical_source_and_events_are_json_ready():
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
    assert empty_images.images == []

    sources = SourcesEvent(data=[source.model_dump(mode="json")])
    token = TokenEvent(data={"text": "Hello"})
    reset = ResetEvent()

    assert sources.name == "sources"
    assert sources.data[0]["chunk_id"] == "c1"
    assert sources.data[0]["retrieval_score"] == 0.42
    assert sources.data[0]["hybrid_rank"] == 3
    assert sources.data[0]["images"] == [{"path": "p1/figure.png", "n": 1}]
    assert token.name == "token"
    assert token.data == {"text": "Hello"}
    assert reset.name == "reset"
    assert reset.data == {}


def test_turn_result_derives_ordered_image_references():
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

    assert result.image_references == [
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
    ]
    assert (
        TurnResult(
            answer="Direct reply",
            cache_outcome=CacheOutcome(status="skipped"),
        ).image_references
        == []
    )


def test_cache_outcome_and_token_payload_reject_invalid_values():
    for status in ("hit", "miss", "error", "skipped"):
        assert CacheOutcome(status=status).status == status
    for write_status in ("pending", "written", "skipped", "error"):
        outcome = CacheOutcome(status="miss", write_status=write_status)
        assert outcome.write_status == write_status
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
        assert outcome.skip_reason == skip_reason
    assert CacheOutcome(status="skipped", skip_reason=None).skip_reason is None
    for kwargs in (
        {"status": "unknown"},
        {"status": "hit", "write_status": "unknown"},
        {"status": "skipped", "skip_reason": "unknown"},
    ):
        with pytest.raises(ValidationError):
            CacheOutcome(**kwargs)
    assert TokenEvent(data={"text": "ok"}).data == {"text": "ok"}
    with pytest.raises(ValidationError):
        TokenEvent(data={"text": 1})


def test_cache_outcome_turn_result_and_generation_error():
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

    assert result.answer == "Supported answer [1]."
    assert result.cache_outcome.status == "hit"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.skip_reason is None
    assert result.cache_outcome.score == 0.99
    assert not hasattr(result, "cache")
    with pytest.raises(ValidationError):
        TurnResult(answer="Answer", cache=cache)
    assert issubclass(GenerationError, Exception)
    assert not hasattr(turn_contract, "RetrievalError")


async def test_canonical_sources_and_typed_result_fields(turn_graph):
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
    turn_graph.llm = ToolChatModel(
        responses=[search("find evidence"), AIMessage(content="Final [1] [2].")]
    )
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[copy.deepcopy(chunks_data)],
        ) as retrieve,
    ):
        events, result = await turn_graph.collect(
            turn_graph.graph(use_cache=False),
            TurnInput(query="find evidence", top_k=2),
        )

    assert result.answer == "Final [1] [2]."
    assert [source.chunk_id for source in result.sources] == ["c1", "c2"]
    first, second = result.sources
    assert isinstance(first, Source)
    assert first.paper_id == known_paper
    assert first.text == "First evidence [1]"
    assert first.score == 0.7
    assert first.retrieval_score == 0.03
    assert first.hybrid_rank == 1
    assert first.images == []
    assert first.payload["title"] == "Existing Title"
    assert first.payload["custom"] == True
    assert first.payload["year"] == "2026"
    assert first.payload["authors"]
    assert second.hybrid_rank == 2
    assert second.payload == {"source": "x"}
    assert second.images == []
    assert result.rewritten_query == "find evidence"
    assert result.search_queries == ["find evidence"]
    assert not result.rerank_fallback
    assert not result.image_fallback
    assert result.cache_outcome.status == "skipped"
    assert result.cache_outcome.skip_reason == "disabled"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.score is None
    assert events == [
        SourcesEvent(
            data=[source.model_dump(mode="json") for source in result.sources]
        ),
        TokenEvent(data={"text": result.answer}),
    ]
    assert retrieve.call_args.kwargs["k"] == 50
    assert turn_graph.rerank_mock.await_args.kwargs["top_n"] == 2
    graph = turn_graph.graph(use_cache=False)
    assert isinstance(graph, RagGraph)
    assert isinstance(graph, TurnRunner)


async def test_direct_reply_emits_empty_sources_then_complete_token(turn_graph):
    llm = ToolChatModel(responses=[AIMessage(content="Hello!")])
    with (
        patch(
            "app.graph.rag_graph.embed_query", return_value=EMBEDDED
        ) as embed,
        patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
    ):
        events, result = await turn_graph.collect(
            turn_graph.graph(llm, use_cache=True), TurnInput(query="Hi")
        )

    assert result.answer == "Hello!"
    assert result.sources == []
    assert result.cache_outcome.status == "miss"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.skip_reason == "no_chunks"
    assert embed.call_count == 1
    retrieve.assert_not_called()
    assert events == [
        SourcesEvent(data=[]),
        TokenEvent(data={"text": "Hello!"}),
    ]


async def test_cache_miss_hit_followup_and_write_skips(turn_graph):
    llm = ToolChatModel(
        responses=[search(), AIMessage(content="Supported [1].")]
    )
    graph = turn_graph.graph(llm, use_cache=True)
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
        assert first.cache_outcome.status == "miss"
        assert first.cache_outcome.write_status == "written"
        assert first.cache_outcome.skip_reason is None
        assert first.cache_outcome.score is None
        assert first.answer == "Supported [1]."
        assert [source.chunk_id for source in first.sources] == ["c1"]
        assert embed.call_count == 1
        assert retrieve.call_args.kwargs["embedded"] == EMBEDDED

        hit_events, second = await turn_graph.collect(
            graph, TurnInput(query="What is the evidence?")
        )
        assert second.cache_outcome.status == "hit"
        assert second.cache_outcome.write_status == "skipped"
        assert second.cache_outcome.skip_reason is None
        assert second.cache_outcome.score >= 0.985
        assert second.answer == first.answer
        assert [source.model_dump() for source in second.sources] == [
            source.model_dump() for source in first.sources
        ]
        assert retrieve.call_count == 1
        assert turn_graph.rerank_mock.await_count == 1
        assert embed.call_count == 2
        assert hit_events == [
            SourcesEvent(
                data=[
                    source.model_dump(mode="json")
                    for source in second.sources
                ]
            ),
            TokenEvent(data={"text": first.answer}),
        ]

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
        llm = ToolChatModel(
            responses=[search(), AIMessage(content=f"{label} [1].")]
        )
        graph = turn_graph.graph(llm, use_cache=True)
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
        assert result.answer == f"{label} [1]."
        assert result.cache_outcome.status == "skipped"
        assert result.cache_outcome.skip_reason == "follow_up"
        assert result.cache_outcome.write_status == "skipped"
        assert result.cache_outcome.score is None
        embed.assert_not_called()
        assert retrieve.call_args.kwargs["embedded"] is None


async def test_cache_disabled_and_error_outcomes(turn_graph):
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
        _, result = await turn_graph.collect(
            turn_graph.graph(llm, use_cache=False), TurnInput(query="disabled q")
        )
    assert result.answer == "Disabled [1]."
    assert result.cache_outcome.status == "skipped"
    assert result.cache_outcome.skip_reason == "disabled"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.score is None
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
        patch.object(turn_graph.cache, "write") as cache_write,
    ):
        _, result = await turn_graph.collect(
            turn_graph.graph(llm, use_cache=True, cache_write_enabled=False),
            TurnInput(query="write disabled q"),
        )
    assert result.cache_outcome.status == "miss"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.skip_reason == "writes_disabled"
    cache_write.assert_not_awaited()

    llm = ToolChatModel(responses=[search(), AIMessage(content="Error [1].")])
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[copy.deepcopy(CHUNKS)],
        ),
        patch.object(turn_graph.cache, "read", side_effect=RuntimeError("offline")),
        patch.object(turn_graph.cache, "write", side_effect=RuntimeError("offline")),
    ):
        _, result = await turn_graph.collect(
            turn_graph.graph(llm, use_cache=True), TurnInput(query="error q")
        )
    assert result.answer == "Error [1]."
    assert result.cache_outcome.status == "error"
    assert result.cache_outcome.write_status == "error"
    assert result.cache_outcome.score is None


async def test_rerank_fallback_sets_flag_and_skips_cache_write(turn_graph):
    llm = ToolChatModel(responses=[search(), AIMessage(content="Fallback [1].")])
    turn_graph.rerank_mock.side_effect = RuntimeError("offline")
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch(
            "app.graph.rag_graph.retrieve_top_k",
            side_effect=[copy.deepcopy(CHUNKS)],
        ),
    ):
        _, result = await turn_graph.collect(
            turn_graph.graph(llm, use_cache=True), TurnInput(query="fallback q")
        )
    assert result.rerank_fallback
    assert not result.image_fallback
    assert result.cache_outcome.status == "miss"
    assert result.cache_outcome.write_status == "skipped"
    assert result.cache_outcome.skip_reason == "fallback"
    assert result.answer == "Fallback [1]."


async def test_agent_directed_retrieval_limits_rejections_and_callbacks(turn_graph):
    capture = CapturePrompts()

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
    turn_graph.llm = ToolChatModel(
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
        events, result = await turn_graph.collect(
            turn_graph.graph(use_cache=False),
            TurnInput(query="original question"),
            config={
                "callbacks": [capture],
                "metadata": {
                    "custom_key": "custom_value",
                    "langfuse_tags": ["eval"],
                },
            },
        )

    captured_prompts = [
        message for batch in capture.prompts for message in batch
    ]
    captured_metadata = capture.metadata
    assert result.answer == "Final [1]."
    assert [source.chunk_id for source in result.sources] == ["c1"]
    assert result.search_queries == ["first query", "target query"]
    assert result.rewritten_query == "target query"
    assert retrieve.call_count == 2
    calls = [call.kwargs["query"] for call in retrieve.call_args_list]
    assert calls == ["first query", "target query"]
    assert len(captured_metadata) >= 4
    assert any(
        "Search request rejected" in str(message.content)
        for message in captured_prompts
    )
    assert any(
        "only one retrieve call per reply" in str(message.content)
        for message in captured_prompts
    )
    assert all(
        meta.get("custom_key") == "custom_value"
        for meta in captured_metadata
    )
    assert all(
        "eval" in meta.get("langfuse_tags", [])
        for meta in captured_metadata
    )
    assert [type(event) for event in events] == [SourcesEvent, TokenEvent]


async def test_multiple_and_empty_retrieve_calls_are_rejected(turn_graph):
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
    turn_graph.llm = ToolChatModel(
        responses=[multiple, empty_query, AIMessage(content="Ignored answer")]
    )
    with (
        patch(
            "app.graph.rag_graph.retrieve_top_k"
        ) as retrieve,
    ):
        events, result = await turn_graph.collect(
            turn_graph.graph(use_cache=False),
            TurnInput(query="rejected calls"),
        )

    retrieve.assert_not_called()
    assert result.answer == SEARCH_FAILED_ANSWER
    assert result.sources == []
    assert result.search_queries == []
    assert events == [
        SourcesEvent(data=[]),
        TokenEvent(data={"text": SEARCH_FAILED_ANSWER}),
    ]


async def test_no_evidence_distinctions(turn_graph):
    cases = [
        ([[]], NO_DOCS_ANSWER),
        ([RuntimeError("offline")], SEARCH_FAILED_ANSWER),
        ([RuntimeError("offline"), []], PARTIAL_SEARCH_ANSWER),
    ]
    for retrieve_outcomes, expected in cases:
        count = len(retrieve_outcomes)
        turn_graph.llm = ToolChatModel(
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
            _, result = await turn_graph.collect(
                turn_graph.graph(use_cache=False),
                TurnInput(query="no evidence"),
            )
        assert result.answer == expected
        assert result.sources == []


async def test_streamed_answer_emits_incremental_tokens(turn_graph):
    turn_graph.llm = ChunkedToolChatModel(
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
        events, result = await turn_graph.collect(
            turn_graph.graph(use_cache=False), TurnInput(query="streamed")
        )

    assert result.answer == "Final answer."
    tokens = [event for event in events if isinstance(event, TokenEvent)]
    assert len(tokens) > 1
    assert "".join(event.data["text"] for event in tokens) == "Final answer."
    source_events = [event for event in events if isinstance(event, SourcesEvent)]
    assert len(source_events) == 1
    assert events[0] == SourcesEvent(
        data=[source.model_dump(mode="json") for source in result.sources]
    )
    assert len(result.sources) == 1


async def test_generation_failures_raise_typed_error(turn_graph):
    turn_graph.llm = ToolChatModel(responses=[AIMessage(content="   ")])
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch("app.graph.rag_graph.retrieve_top_k") as retrieve,
    ):
        with pytest.raises(GenerationError, match="empty answer"):
            await turn_graph.graph(use_cache=False).run_turn(
                TurnInput(query="empty answer")
            )
    retrieve.assert_not_called()

    failing = ScriptedImageChatModel(
        api_key=SecretStr("test"),
        model="test",
        responses=[RuntimeError("provider down")],
    )
    with (
        patch("app.graph.rag_graph.embed_query", return_value=EMBEDDED),
        patch("app.graph.rag_graph.retrieve_top_k", side_effect=[]),
    ):
        with pytest.raises(GenerationError, match="provider down"):
            await turn_graph.graph(
                failing, use_cache=False, use_images=True
            ).run_turn(TurnInput(query="model failure"))

    turn_graph.llm = ToolChatModel(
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
        with pytest.raises(
            GenerationError, match="tool after the search limit"
        ):
            await turn_graph.graph(use_cache=False).run_turn(
                TurnInput(query="tool after budget")
            )
    assert retrieve.call_count == 3


async def test_tool_request_after_budget_is_not_swallowed_by_image_fallback(
    turn_graph,
):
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
            api_key=SecretStr("test"),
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
            with pytest.raises(
                GenerationError, match="tool after the search limit"
            ):
                await turn_graph.graph(
                    llm, use_cache=False, use_images=True
                ).run_turn(TurnInput(query="tool after budget with images"))
    assert retrieve.call_count == 3


async def test_public_graph_construction_is_facade_only(turn_graph):
    facade = turn_graph.graph(turn_graph.llm, use_cache=False)
    assert isinstance(facade, RagGraph)
    assert isinstance(facade, TurnRunner)
    assert not hasattr(facade, "ainvoke")
    assert not hasattr(facade, "astream")
    assert not hasattr(rag_graph_module, "build_legacy_rag_graph")
    assert not hasattr(rag_graph_module, "RetrievalError")
    assert not hasattr(rag_graph_module, "CompiledStateGraph")


async def test_streamed_answer_with_images_and_non_streamed_cache_hit(turn_graph):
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
            api_key=SecretStr("test"),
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
                TurnInput(query="images"),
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
    final_sources = [source.model_dump(mode="json") for source in result.sources]
    assert events == [
        SourcesEvent(data=first_sources),
        TokenEvent(data={"text": "Final "}),
        TokenEvent(data={"text": "with image."}),
        SourcesEvent(data=final_sources),
    ]
    assert events[-1].data[0]["images"] == [
        {"path": "figures/fig1.png", "n": 1}
    ]


async def test_cache_hit_with_images_matches_non_streamed_sequence(turn_graph):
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
            api_key=SecretStr("test"),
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=True, use_images=True),
                TurnInput(query="Same question"),
            )
            assert result.cache_outcome.status == "miss"
            assert events == [
                SourcesEvent(
                    data=[
                        source.model_dump(mode="json")
                        for source in result.sources
                    ]
                ),
                TokenEvent(data={"text": "Image answer [1]."}),
            ]
            assert result.sources[0].images[0].model_dump() == {
                "path": "figures/fig1.png",
                "n": 1,
            }
            hit_events, hit = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=True, use_images=True),
                TurnInput(query="Same question"),
            )
            assert hit.cache_outcome.status == "hit"
            assert hit.cache_outcome.write_status == "skipped"
            assert retrieve.call_count == 1
            assert hit_events == [
                SourcesEvent(
                    data=[
                        source.model_dump(mode="json")
                        for source in hit.sources
                    ]
                ),
                TokenEvent(data={"text": "Image answer [1]."}),
            ]
            assert hit.sources[0].images[0].model_dump() == {
                "path": "figures/fig1.png",
                "n": 1,
            }


async def test_image_fallback_after_streamed_text_resets_before_retry(turn_graph):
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
            api_key=SecretStr("test"),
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=False, use_images=True),
                TurnInput(query="fallback"),
            )

    assert result.answer == "Recovered answer."
    assert result.image_fallback
    assert [image.model_dump() for image in result.sources[0].images] == []
    assert events == [
        SourcesEvent(
            data=[source.model_dump(mode="json") for source in result.sources]
        ),
        TokenEvent(data={"text": "Partial "}),
        ResetEvent(data={}),
        TokenEvent(data={"text": "Recovered "}),
        TokenEvent(data={"text": "answer."}),
    ]


async def test_image_fallback_before_streamed_text_emits_no_reset(turn_graph):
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
            api_key=SecretStr("test"),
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
            events, result = await turn_graph.collect(
                turn_graph.graph(llm, use_cache=False, use_images=True),
                TurnInput(query="fallback early"),
            )

    assert result.answer == "Recovered answer."
    assert result.image_fallback
    assert [image.model_dump() for image in result.sources[0].images] == []
    assert not any(isinstance(event, ResetEvent) for event in events)
    assert events == [
        SourcesEvent(
            data=[source.model_dump(mode="json") for source in result.sources]
        ),
        TokenEvent(data={"text": "Recovered "}),
        TokenEvent(data={"text": "answer."}),
    ]
