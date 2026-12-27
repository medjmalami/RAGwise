"""Focused controller/SSE checks with a fake TurnRunner."""

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.controllers import controller
from app.db.models import MessageRole
from app.graph.turn import (
    CacheOutcome,
    GenerationError,
    ResetEvent,
    Source,
    SourceImage,
    SourcesEvent,
    TokenEvent,
    TurnInput,
    TurnResult,
    TurnRunner,
)
from app.services.conversation_service import build_title


def make_source(
    *,
    chunk_id="c1",
    paper_id="paper-1",
    text="Evidence",
    images=None,
):
    return Source(
        score=0.9,
        retrieval_score=0.4,
        hybrid_rank=1,
        chunk_id=chunk_id,
        paper_id=paper_id,
        text=text,
        payload={"title": "Paper"},
        images=images or [],
    )


def make_result(*, answer="Authoritative answer [1].", sources=None):
    return TurnResult(
        answer=answer,
        sources=list(sources or [make_source()]),
        rewritten_query="rewritten query",
        search_queries=["rewritten query"],
        rerank_fallback=False,
        image_fallback=False,
        cache_outcome=CacheOutcome(
            status="miss", score=None, write_status="written", skip_reason=None
        ),
    )


class FakeTurnRunner:
    def __init__(
        self,
        *,
        events=(),
        result=None,
        error=None,
        hold_before=None,
        hold_after=None,
        on_start=None,
    ):
        self.events = list(events)
        self.result = result
        self.error = error
        self.hold_before = hold_before
        self.hold_after = hold_after
        self.on_start = on_start
        self.turns = []
        self.configs = []
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def stream_turn(self, turn, config=None):
        self.turns.append(turn)
        self.configs.append(config)
        self.started.set()
        if self.on_start is not None:
            self.on_start()
        try:
            if self.hold_before is not None:
                await self.hold_before.wait()
            for index, event in enumerate(self.events):
                yield event
                if self.hold_after is not None and index == 0:
                    await self.hold_after.wait()
            if self.error is not None:
                raise self.error
            if self.result is not None:
                yield self.result
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def run_turn(self, turn, config=None):
        raise AssertionError("The controller must consume stream_turn")


class FakeSession:
    def __init__(self, on_commit=None):
        self.on_commit = on_commit
        self.commit_calls = 0
        self.entered = False
        self.exited = False

    async def __aenter__(self):
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.exited = True
        return False

    async def commit(self):
        self.commit_calls += 1
        if self.on_commit is not None:
            await self.on_commit()


class FakeSessionFactory:
    def __init__(self, on_commit=None):
        self.on_commit = on_commit
        self.sessions = []

    def __call__(self):
        session = FakeSession(self.on_commit)
        self.sessions.append(session)
        return session


@pytest.fixture
def env():
    return SimpleNamespace(
        title_llm=SimpleNamespace(name="title-llm"),
        summary_llm=SimpleNamespace(name="summary-llm"),
    )


def make_context(
    *,
    query="What is RAG?",
    is_new=True,
    history=None,
    summary=None,
    existing_title=None,
    summary_upto_id=None,
    user_id=7,
):
    return controller.TurnContext(
        query=query,
        user_id=user_id,
        conversation_id=uuid4(),
        is_new=is_new,
        history=list(history or []),
        existing_title=existing_title,
        summary=summary,
        summary_upto_id=summary_upto_id,
    )


def parse_frames(frames):
    events = []
    for frame in frames:
        assert frame.endswith("\n\n"), frame
        lines = frame[:-2].split("\n")
        assert len(lines) == 2, frame
        assert lines[0].startswith("event: "), frame
        assert lines[1].startswith("data: "), frame
        event = lines[0][len("event: ") :]
        data = json.loads(lines[1][len("data: ") :])
        events.append((event, data))
    return events


async def collect_frames(env, ctx, runner):
    return [
        frame
        async for frame in controller.stream_rag_answer(
            ctx, runner, env.title_llm, env.summary_llm
        )
    ]


async def test_streams_events_sources_before_tokens_reset_and_canonical_done(env):
    event_source = make_source(chunk_id="event-chunk", text="Event source")
    result_source = make_source(
        chunk_id="result-chunk",
        text="Result source",
        images=[SourceImage(path="paper-1/figure.png", n=1)],
    )
    result = make_result(answer="Authoritative [1].", sources=[result_source])
    runner = FakeTurnRunner(
        events=[
            SourcesEvent(data=[event_source.model_dump(mode="json")]),
            TokenEvent(data={"text": "partial "}),
            ResetEvent(),
            TokenEvent(data={"text": "final"}),
        ],
        result=result,
    )
    assert isinstance(runner, TurnRunner)
    ctx = make_context(query="What is RAG?")
    persist = AsyncMock()
    handler = SimpleNamespace(last_trace_id="trace-123")
    with (
        patch.object(
            controller, "generate_title", new=AsyncMock(return_value="Generated title")
        ),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(controller, "CallbackHandler", return_value=handler),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
    ):
        frames = await collect_frames(env, ctx, runner)

    events = parse_frames(frames)
    event_names = [name for name, _ in events]
    assert event_names.count("title") == 1
    assert events[-1][0] == "done"
    assert event_names.count("done") == 1
    assert event_names.index("sources") < event_names.index("token")
    assert "error" not in event_names

    semantic = [(name, data) for name, data in events if name != "title"]
    assert semantic == [
        ("sources", [event_source.model_dump(mode="json")]),
        ("token", {"text": "partial "}),
        ("reset", {}),
        ("token", {"text": "final"}),
        (
            "done",
            {
                "conversation_id": str(ctx.conversation_id),
                "title": "Generated title",
                "answer": "Authoritative [1].",
                "sources": [result_source.model_dump(mode="json")],
            },
        ),
    ]

    turn = runner.turns[0]
    assert isinstance(turn, TurnInput)
    assert turn.query == "What is RAG?"
    assert turn.history == []
    assert turn.summary is None
    assert turn.top_k == 5
    assert runner.configs[0]["callbacks"] == [handler]

    persist.assert_awaited_once()
    kwargs = persist.await_args.kwargs
    assert kwargs["title"] == "Generated title"
    assert kwargs["answer"] == result.answer
    assert kwargs["sources"] == [result_source]
    assert kwargs["trace_id"] == "trace-123"


async def test_generation_failure_maps_to_generation_detail_and_persists_nothing(env):
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[])],
        error=GenerationError("model failed"),
    )
    ctx = make_context(existing_title="Existing")
    persist = AsyncMock()
    with (
        patch.object(controller, "_make_title", new=AsyncMock(return_value="Title")),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
    ):
        frames = await collect_frames(env, ctx, runner)

    events = parse_frames(frames)
    assert events == [
        ("sources", []),
        ("error", {"detail": "LLM generation failed: model failed"}),
    ]
    persist.assert_not_awaited()


async def test_persistence_failure_maps_to_save_detail_and_sends_no_done(env):
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
        result=make_result(),
    )
    ctx = make_context(existing_title="Existing")
    persist = AsyncMock(side_effect=SQLAlchemyError("database unavailable"))
    with (
        patch.object(controller, "_make_title", new=AsyncMock(return_value="Title")),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
        patch.object(controller.logger, "exception"),
    ):
        frames = await collect_frames(env, ctx, runner)

    events = parse_frames(frames)
    assert events[-1] == ("error", {"detail": "Failed to save conversation"})
    assert "done" not in [name for name, _ in events]
    persist.assert_awaited_once()


async def test_unexpected_failure_maps_to_internal_error_and_persists_nothing(env):
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[])],
        error=RuntimeError("boom"),
    )
    ctx = make_context(existing_title="Existing")
    persist = AsyncMock()
    with (
        patch.object(controller, "_make_title", new=AsyncMock(return_value="Title")),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
        patch.object(controller.logger, "exception"),
    ):
        frames = await collect_frames(env, ctx, runner)

    events = parse_frames(frames)
    assert events == [
        ("sources", []),
        ("error", {"detail": "Internal error"}),
    ]
    persist.assert_not_awaited()


async def test_title_fallback_is_emitted_and_persisted(env):
    query = "  Explain   RAG\n please "
    expected_title = build_title(query)
    for mode in ("raises", "returns_none"):
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
            result=make_result(),
        )
        ctx = make_context(query=query, existing_title=None)
        persist = AsyncMock()
        if mode == "raises":
            title_mock = AsyncMock(side_effect=RuntimeError("title down"))
        else:
            title_mock = AsyncMock(return_value=None)
        with (
            patch.object(controller, "generate_title", new=title_mock),
            patch.object(controller, "_persist_turn", new=persist),
            patch.object(
                controller,
                "CallbackHandler",
                return_value=SimpleNamespace(last_trace_id="trace"),
            ),
            patch.object(
                controller, "propagate_attributes", return_value=nullcontext()
            ),
            patch.object(controller.logger, "exception"),
        ):
            frames = await collect_frames(env, ctx, runner)

        events = parse_frames(frames)
        assert [data for name, data in events if name == "title"] == [
            {"title": expected_title}
        ]
        done = [data for name, data in events if name == "done"]
        assert len(done) == 1
        assert done[0]["title"] == expected_title
        persist.assert_awaited_once()
        assert persist.await_args.kwargs["title"] == expected_title


async def test_title_generation_runs_in_parallel_with_the_turn_stream(env):
    title_started = asyncio.Event()
    stream_started = asyncio.Event()

    async def title_impl(llm, query):
        title_started.set()
        await asyncio.wait_for(stream_started.wait(), timeout=2)
        return "Parallel title"

    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
        result=make_result(),
        on_start=stream_started.set,
    )
    ctx = make_context(existing_title=None)
    persist = AsyncMock()
    with (
        patch.object(
            controller, "generate_title", new=AsyncMock(side_effect=title_impl)
        ),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
    ):
        frames = await asyncio.wait_for(collect_frames(env, ctx, runner), timeout=2)

    events = parse_frames(frames)
    assert title_started.is_set()
    assert stream_started.is_set()
    assert [data for name, data in events if name == "title"] == [
        {"title": "Parallel title"}
    ]
    assert events[-1][0] == "done"
    assert events[-1][1]["title"] == "Parallel title"


async def test_trace_metadata_resolved_top_k_compaction_and_trace_id(env):
    history = [
        {
            "id": 10,
            "role": "user",
            "content": "Earlier question",
            "paper_ids": [],
        },
        {
            "id": 11,
            "role": "assistant",
            "content": "Earlier answer",
            "paper_ids": ["paper-1"],
        },
    ]
    compacted_history = [history[-1]]
    ctx = make_context(
        query="Follow-up question",
        is_new=False,
        history=history,
        summary="Old summary",
        existing_title="Existing title",
        summary_upto_id=9,
        user_id=42,
    )
    result = make_result()
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
        result=result,
    )
    handler = SimpleNamespace(last_trace_id="trace-456")
    trace_calls = []

    def fake_propagate(**kwargs):
        trace_calls.append(kwargs)
        return nullcontext()

    sessions = FakeSessionFactory()
    compact = AsyncMock(return_value=("Compacted summary", compacted_history))
    persist = AsyncMock()
    with (
        patch.object(controller, "AsyncSessionLocal", new=sessions),
        patch.object(controller, "compact_history", new=compact),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(controller, "CallbackHandler", return_value=handler),
        patch.object(controller, "propagate_attributes", side_effect=fake_propagate),
    ):
        frames = await collect_frames(env, ctx, runner)

    events = parse_frames(frames)
    assert [name for name, _ in events] == ["sources", "token", "done"]
    assert events[-1][1]["title"] == "Existing title"

    assert len(sessions.sessions) == 1
    compact.assert_awaited_once()
    compact_kwargs = compact.await_args.kwargs
    assert compact.await_args.args[0] == env.summary_llm
    assert compact.await_args.args[1] is sessions.sessions[0]
    assert compact_kwargs["conversation_id"] == ctx.conversation_id
    assert compact_kwargs["summary"] == "Old summary"
    assert compact_kwargs["summary_upto_id"] == 9
    assert compact_kwargs["history"] == history
    assert compact_kwargs["config"]["callbacks"] == [handler]

    turns = runner.turns
    assert len(turns) == 1
    turn = turns[0]
    assert isinstance(turn, TurnInput)
    assert turn.query == "Follow-up question"
    assert turn.summary == "Compacted summary"
    assert turn.top_k == 5
    assert len(turn.history) == 1
    assert turn.history[0].role == "assistant"
    assert turn.history[0].content == "Earlier answer"
    assert turn.history[0].paper_ids == ["paper-1"]

    assert len(trace_calls) == 2
    assert trace_calls[0]["trace_name"] == "summarize-history"
    assert trace_calls[0]["tags"] == ["summary"]
    assert trace_calls[1] == {
        "trace_name": "rag-answer",
        "user_id": "42",
        "session_id": str(ctx.conversation_id),
        "tags": ["rag"],
        "metadata": {
            "top_k": str(turn.top_k),
            "history_len": "1",
            "has_summary": "true",
            "streaming": "true",
        },
    }
    assert trace_calls[1]["metadata"]["top_k"] == "5"
    persist.assert_awaited_once()
    persist_kwargs = persist.await_args.kwargs
    assert persist_kwargs["trace_id"] == "trace-456"
    assert persist_kwargs["sources"] == result.sources


async def test_keepalive_comment_is_sent_while_waiting_for_first_event(env):
    gate = asyncio.Event()
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
        result=make_result(),
        hold_before=gate,
    )
    ctx = make_context(existing_title="Existing")
    persist = AsyncMock()
    with (
        patch.object(controller, "_make_title", new=AsyncMock(return_value="Title")),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
        patch.object(controller, "KEEPALIVE_SECONDS", 0.01),
    ):
        agen = controller.stream_rag_answer(
            ctx, runner, env.title_llm, env.summary_llm
        )
        first = await asyncio.wait_for(agen.__anext__(), timeout=1)
        assert first == ": keepalive\n\n"
        gate.set()
        remaining = [frame async for frame in agen]

    events = parse_frames(remaining)
    assert [name for name, _ in events] == ["sources", "token", "done"]
    persist.assert_awaited_once()


async def test_cancellation_stops_producer_and_persists_nothing(env):
    hold_after = asyncio.Event()
    runner = FakeTurnRunner(
        events=[SourcesEvent(data=[])],
        result=make_result(),
        hold_after=hold_after,
    )
    ctx = make_context(existing_title="Existing")
    persist = AsyncMock()
    with (
        patch.object(controller, "_make_title", new=AsyncMock(return_value="Title")),
        patch.object(controller, "_persist_turn", new=persist),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
    ):
        agen = controller.stream_rag_answer(
            ctx, runner, env.title_llm, env.summary_llm
        )
        first = await asyncio.wait_for(agen.__anext__(), timeout=1)
        assert parse_frames([first]) == [("sources", [])]
        await asyncio.sleep(0)
        await agen.aclose()
        await asyncio.wait_for(runner.cancelled.wait(), timeout=1)
        await asyncio.sleep(0)

    persist.assert_not_awaited()


async def test_done_is_emitted_after_single_transaction_commit(env):
    source = make_source(
        chunk_id="stored-1",
        paper_id="paper-9",
        text="Stored passage",
        images=[SourceImage(path="paper-9/figure.png", n=2)],
    )
    result = make_result(answer="Persisted answer [1].", sources=[source])
    runner = FakeTurnRunner(
        events=[
            SourcesEvent(data=[source.model_dump(mode="json")]),
            TokenEvent(data={"text": "streamed text"}),
        ],
        result=result,
    )
    ctx = make_context(query="Persist this turn", existing_title=None)
    commit_started = asyncio.Event()
    release_commit = asyncio.Event()

    async def commit():
        commit_started.set()
        await release_commit.wait()

    sessions = FakeSessionFactory(on_commit=commit)
    create_conversation = AsyncMock()
    add_message = AsyncMock()
    touch_conversation = AsyncMock()
    frames = []

    async def consume():
        async for frame in controller.stream_rag_answer(
            ctx, runner, env.title_llm, env.summary_llm
        ):
            frames.append(frame)

    with (
        patch.object(controller, "AsyncSessionLocal", new=sessions),
        patch.object(
            controller, "create_conversation", new=create_conversation
        ),
        patch.object(controller, "add_message", new=add_message),
        patch.object(controller, "touch_conversation", new=touch_conversation),
        patch.object(
            controller, "generate_title", new=AsyncMock(return_value="Turn title")
        ),
        patch.object(
            controller,
            "CallbackHandler",
            return_value=SimpleNamespace(last_trace_id="trace-789"),
        ),
        patch.object(
            controller, "propagate_attributes", return_value=nullcontext()
        ),
    ):
        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(commit_started.wait(), timeout=2)
        await asyncio.sleep(0)
        before_commit = parse_frames(frames)
        assert "done" not in [name for name, _ in before_commit]
        assert "error" not in [name for name, _ in before_commit]
        release_commit.set()
        await asyncio.wait_for(consumer, timeout=2)

    events = parse_frames(frames)
    assert events[-1][0] == "done"
    assert events[-1][1]["answer"] == "Persisted answer [1]."
    assert events[-1][1]["title"] == "Turn title"
    assert events[-1][1]["conversation_id"] == str(ctx.conversation_id)
    assert events[-1][1]["sources"] == [source.model_dump(mode="json")]

    assert len(sessions.sessions) == 1
    session = sessions.sessions[0]
    assert session.commit_calls == 1
    assert session.exited
    create_conversation.assert_awaited_once()
    assert create_conversation.await_args.kwargs == {
        "conversation_id": ctx.conversation_id,
        "user_id": ctx.user_id,
        "title": "Turn title",
    }
    assert add_message.await_count == 2
    user_call, assistant_call = add_message.await_args_list
    assert user_call.kwargs["role"] == MessageRole.user
    assert user_call.kwargs["content"] == "Persist this turn"
    assert assistant_call.kwargs["role"] == MessageRole.assistant
    assert assistant_call.kwargs["content"] == "Persisted answer [1]."
    assert assistant_call.kwargs["trace_id"] == "trace-789"
    assert assistant_call.kwargs["sources"] == [
        {
            "paper_id": "paper-9",
            "chunk_id": "stored-1",
            "score": 0.9,
            "retrieval_score": 0.4,
            "hybrid_rank": 1,
            "images": [{"path": "paper-9/figure.png", "n": 2}],
        }
    ]
    touch_conversation.assert_not_awaited()


async def test_empty_query_is_400_before_any_db_work():
    db = AsyncMock()
    with pytest.raises(HTTPException) as error:
        await controller.prepare_turn(
            query="  \n ", conversation_id=None, user_id=1, db=db
        )
    assert error.value.status_code == 400
    assert error.value.detail == "Query cannot be empty"
    db.commit.assert_not_awaited()


async def test_missing_or_foreign_conversation_is_404_before_stream():
    db = AsyncMock()
    with (
        patch.object(
            controller,
            "get_owned_conversation",
            new=AsyncMock(return_value=None),
        ),
        patch.object(controller, "get_history", new=AsyncMock()) as get_history,
    ):
        with pytest.raises(HTTPException) as error:
            await controller.prepare_turn(
                query="Question", conversation_id=uuid4(), user_id=1, db=db
            )
    assert error.value.status_code == 404
    assert error.value.detail == "Conversation not found"
    get_history.assert_not_awaited()
    db.commit.assert_not_awaited()


async def test_existing_conversation_loads_history_after_summary_and_commits():
    db = AsyncMock()
    conversation_id = uuid4()
    conversation = SimpleNamespace(
        title="Existing title",
        summary="Earlier summary",
        summary_upto_message_id=12,
    )
    history = [
        {
            "id": 13,
            "role": "user",
            "content": "Next question",
            "paper_ids": [],
        }
    ]
    with (
        patch.object(
            controller,
            "get_owned_conversation",
            new=AsyncMock(return_value=conversation),
        ) as get_owned,
        patch.object(
            controller, "get_history", new=AsyncMock(return_value=history)
        ) as get_history,
    ):
        ctx = await controller.prepare_turn(
            query="A follow-up?",
            conversation_id=conversation_id,
            user_id=42,
            db=db,
        )

    get_owned.assert_awaited_once_with(
        db, conversation_id=conversation_id, user_id=42
    )
    get_history.assert_awaited_once_with(db, conversation_id, after_id=12)
    db.commit.assert_awaited_once()
    assert ctx.query == "A follow-up?"
    assert ctx.user_id == 42
    assert ctx.conversation_id == conversation_id
    assert not ctx.is_new
    assert ctx.history == history
    assert ctx.existing_title == "Existing title"
    assert ctx.summary == "Earlier summary"
    assert ctx.summary_upto_id == 12
