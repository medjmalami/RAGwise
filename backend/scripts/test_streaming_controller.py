"""Focused controller/SSE checks with a fake TurnRunner.

Run from backend: PYTHONPATH=. .venv/bin/python scripts/test_streaming_controller.py
"""

import asyncio
import json
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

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


class StreamingControllerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.title_llm = SimpleNamespace(name="title-llm")
        self.summary_llm = SimpleNamespace(name="summary-llm")

    def make_context(
        self,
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

    def parse_frames(self, frames):
        events = []
        for frame in frames:
            self.assertTrue(frame.endswith("\n\n"), frame)
            lines = frame[:-2].split("\n")
            self.assertEqual(len(lines), 2, frame)
            self.assertTrue(lines[0].startswith("event: "), frame)
            self.assertTrue(lines[1].startswith("data: "), frame)
            event = lines[0][len("event: ") :]
            data = json.loads(lines[1][len("data: ") :])
            events.append((event, data))
        return events

    async def collect_frames(self, ctx, runner):
        return [
            frame
            async for frame in controller.stream_rag_answer(
                ctx, runner, self.title_llm, self.summary_llm
            )
        ]

    async def test_streams_events_sources_before_tokens_reset_and_canonical_done(self):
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
        self.assertIsInstance(runner, TurnRunner)
        ctx = self.make_context(query="What is RAG?")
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
            frames = await self.collect_frames(ctx, runner)

        events = self.parse_frames(frames)
        event_names = [name for name, _ in events]
        self.assertEqual(event_names.count("title"), 1)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(event_names.count("done"), 1)
        self.assertLess(event_names.index("sources"), event_names.index("token"))
        self.assertNotIn("error", event_names)

        semantic = [(name, data) for name, data in events if name != "title"]
        self.assertEqual(
            semantic,
            [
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
            ],
        )

        turn = runner.turns[0]
        self.assertIsInstance(turn, TurnInput)
        self.assertEqual(turn.query, "What is RAG?")
        self.assertEqual(turn.history, [])
        self.assertIsNone(turn.summary)
        self.assertEqual(turn.top_k, 5)
        self.assertEqual(runner.configs[0]["callbacks"], [handler])

        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        self.assertEqual(kwargs["title"], "Generated title")
        self.assertEqual(kwargs["answer"], result.answer)
        self.assertEqual(kwargs["sources"], [result_source])
        self.assertEqual(kwargs["trace_id"], "trace-123")

    async def test_generation_failure_maps_to_generation_detail_and_persists_nothing(self):
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[])],
            error=GenerationError("model failed"),
        )
        ctx = self.make_context(existing_title="Existing")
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
            frames = await self.collect_frames(ctx, runner)

        events = self.parse_frames(frames)
        self.assertEqual(
            events,
            [
                ("sources", []),
                ("error", {"detail": "LLM generation failed: model failed"}),
            ],
        )
        persist.assert_not_awaited()

    async def test_persistence_failure_maps_to_save_detail_and_sends_no_done(self):
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
            result=make_result(),
        )
        ctx = self.make_context(existing_title="Existing")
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
            frames = await self.collect_frames(ctx, runner)

        events = self.parse_frames(frames)
        self.assertEqual(
            events[-1],
            ("error", {"detail": "Failed to save conversation"}),
        )
        self.assertNotIn("done", [name for name, _ in events])
        persist.assert_awaited_once()

    async def test_unexpected_failure_maps_to_internal_error_and_persists_nothing(self):
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[])],
            error=RuntimeError("boom"),
        )
        ctx = self.make_context(existing_title="Existing")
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
            frames = await self.collect_frames(ctx, runner)

        events = self.parse_frames(frames)
        self.assertEqual(
            events,
            [
                ("sources", []),
                ("error", {"detail": "Internal error"}),
            ],
        )
        persist.assert_not_awaited()

    async def test_title_fallback_is_emitted_and_persisted(self):
        query = "  Explain   RAG\n please "
        expected_title = build_title(query)
        for mode in ("raises", "returns_none"):
            with self.subTest(mode=mode):
                runner = FakeTurnRunner(
                    events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
                    result=make_result(),
                )
                ctx = self.make_context(query=query, existing_title=None)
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
                    frames = await self.collect_frames(ctx, runner)

                events = self.parse_frames(frames)
                self.assertEqual(
                    [data for name, data in events if name == "title"],
                    [{"title": expected_title}],
                )
                done = [data for name, data in events if name == "done"]
                self.assertEqual(len(done), 1)
                self.assertEqual(done[0]["title"], expected_title)
                persist.assert_awaited_once()
                self.assertEqual(persist.await_args.kwargs["title"], expected_title)

    async def test_title_generation_runs_in_parallel_with_the_turn_stream(self):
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
        ctx = self.make_context(existing_title=None)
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
            frames = await asyncio.wait_for(self.collect_frames(ctx, runner), timeout=2)

        events = self.parse_frames(frames)
        self.assertTrue(title_started.is_set())
        self.assertTrue(stream_started.is_set())
        self.assertEqual(
            [data for name, data in events if name == "title"],
            [{"title": "Parallel title"}],
        )
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["title"], "Parallel title")

    async def test_trace_metadata_resolved_top_k_compaction_and_trace_id(self):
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
        ctx = self.make_context(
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
            frames = await self.collect_frames(ctx, runner)

        events = self.parse_frames(frames)
        self.assertEqual(
            [name for name, _ in events],
            ["sources", "token", "done"],
        )
        self.assertEqual(events[-1][1]["title"], "Existing title")

        self.assertEqual(len(sessions.sessions), 1)
        compact.assert_awaited_once()
        compact_kwargs = compact.await_args.kwargs
        self.assertEqual(compact.await_args.args[0], self.summary_llm)
        self.assertIs(compact.await_args.args[1], sessions.sessions[0])
        self.assertEqual(compact_kwargs["conversation_id"], ctx.conversation_id)
        self.assertEqual(compact_kwargs["summary"], "Old summary")
        self.assertEqual(compact_kwargs["summary_upto_id"], 9)
        self.assertEqual(compact_kwargs["history"], history)
        self.assertEqual(
            compact_kwargs["config"]["callbacks"], [handler]
        )

        turns = runner.turns
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertIsInstance(turn, TurnInput)
        self.assertEqual(turn.query, "Follow-up question")
        self.assertEqual(turn.summary, "Compacted summary")
        self.assertEqual(turn.top_k, 5)
        self.assertEqual(len(turn.history), 1)
        self.assertEqual(turn.history[0].role, "assistant")
        self.assertEqual(turn.history[0].content, "Earlier answer")
        self.assertEqual(turn.history[0].paper_ids, ["paper-1"])

        self.assertEqual(len(trace_calls), 2)
        self.assertEqual(trace_calls[0]["trace_name"], "summarize-history")
        self.assertEqual(trace_calls[0]["tags"], ["summary"])
        self.assertEqual(
            trace_calls[1],
            {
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
            },
        )
        self.assertEqual(trace_calls[1]["metadata"]["top_k"], "5")
        persist.assert_awaited_once()
        persist_kwargs = persist.await_args.kwargs
        self.assertEqual(persist_kwargs["trace_id"], "trace-456")
        self.assertEqual(persist_kwargs["sources"], result.sources)

    async def test_keepalive_comment_is_sent_while_waiting_for_first_event(self):
        gate = asyncio.Event()
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[]), TokenEvent(data={"text": "Hi"})],
            result=make_result(),
            hold_before=gate,
        )
        ctx = self.make_context(existing_title="Existing")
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
                ctx, runner, self.title_llm, self.summary_llm
            )
            first = await asyncio.wait_for(agen.__anext__(), timeout=1)
            self.assertEqual(first, ": keepalive\n\n")
            gate.set()
            remaining = [frame async for frame in agen]

        events = self.parse_frames(remaining)
        self.assertEqual(
            [name for name, _ in events],
            ["sources", "token", "done"],
        )
        persist.assert_awaited_once()

    async def test_cancellation_stops_producer_and_persists_nothing(self):
        hold_after = asyncio.Event()
        runner = FakeTurnRunner(
            events=[SourcesEvent(data=[])],
            result=make_result(),
            hold_after=hold_after,
        )
        ctx = self.make_context(existing_title="Existing")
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
                ctx, runner, self.title_llm, self.summary_llm
            )
            first = await asyncio.wait_for(agen.__anext__(), timeout=1)
            self.assertEqual(
                self.parse_frames([first]),
                [("sources", [])],
            )
            await asyncio.sleep(0)
            await agen.aclose()
            await asyncio.wait_for(runner.cancelled.wait(), timeout=1)
            await asyncio.sleep(0)

        persist.assert_not_awaited()

    async def test_done_is_emitted_after_single_transaction_commit(self):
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
        ctx = self.make_context(query="Persist this turn", existing_title=None)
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
                ctx, runner, self.title_llm, self.summary_llm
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
            before_commit = self.parse_frames(frames)
            self.assertNotIn("done", [name for name, _ in before_commit])
            self.assertNotIn("error", [name for name, _ in before_commit])
            release_commit.set()
            await asyncio.wait_for(consumer, timeout=2)

        events = self.parse_frames(frames)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["answer"], "Persisted answer [1].")
        self.assertEqual(events[-1][1]["title"], "Turn title")
        self.assertEqual(events[-1][1]["conversation_id"], str(ctx.conversation_id))
        self.assertEqual(
            events[-1][1]["sources"], [source.model_dump(mode="json")]
        )

        self.assertEqual(len(sessions.sessions), 1)
        session = sessions.sessions[0]
        self.assertEqual(session.commit_calls, 1)
        self.assertTrue(session.exited)
        create_conversation.assert_awaited_once()
        self.assertEqual(
            create_conversation.await_args.kwargs,
            {
                "conversation_id": ctx.conversation_id,
                "user_id": ctx.user_id,
                "title": "Turn title",
            },
        )
        self.assertEqual(add_message.await_count, 2)
        user_call, assistant_call = add_message.await_args_list
        self.assertEqual(user_call.kwargs["role"], MessageRole.user)
        self.assertEqual(user_call.kwargs["content"], "Persist this turn")
        self.assertEqual(assistant_call.kwargs["role"], MessageRole.assistant)
        self.assertEqual(assistant_call.kwargs["content"], "Persisted answer [1].")
        self.assertEqual(assistant_call.kwargs["trace_id"], "trace-789")
        self.assertEqual(
            assistant_call.kwargs["sources"],
            [
                {
                    "paper_id": "paper-9",
                    "chunk_id": "stored-1",
                    "score": 0.9,
                    "retrieval_score": 0.4,
                    "hybrid_rank": 1,
                    "images": [{"path": "paper-9/figure.png", "n": 2}],
                }
            ],
        )
        touch_conversation.assert_not_awaited()


class PrepareTurnTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_query_is_400_before_any_db_work(self):
        db = AsyncMock()
        with self.assertRaises(HTTPException) as error:
            await controller.prepare_turn(
                query="  \n ", conversation_id=None, user_id=1, db=db
            )
        self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(error.exception.detail, "Query cannot be empty")
        db.commit.assert_not_awaited()

    async def test_missing_or_foreign_conversation_is_404_before_stream(self):
        db = AsyncMock()
        with (
            patch.object(
                controller,
                "get_owned_conversation",
                new=AsyncMock(return_value=None),
            ),
            patch.object(controller, "get_history", new=AsyncMock()) as get_history,
        ):
            with self.assertRaises(HTTPException) as error:
                await controller.prepare_turn(
                    query="Question", conversation_id=uuid4(), user_id=1, db=db
                )
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(error.exception.detail, "Conversation not found")
        get_history.assert_not_awaited()
        db.commit.assert_not_awaited()

    async def test_existing_conversation_loads_history_after_summary_and_commits(self):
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
        self.assertEqual(ctx.query, "A follow-up?")
        self.assertEqual(ctx.user_id, 42)
        self.assertEqual(ctx.conversation_id, conversation_id)
        self.assertFalse(ctx.is_new)
        self.assertEqual(ctx.history, history)
        self.assertEqual(ctx.existing_title, "Existing title")
        self.assertEqual(ctx.summary, "Earlier summary")
        self.assertEqual(ctx.summary_upto_id, 12)


if __name__ == "__main__":
    unittest.main()
