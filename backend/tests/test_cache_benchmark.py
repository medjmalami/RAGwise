"""Focused checks for the semantic cache benchmark's typed turn usage."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from app.cache import evaluate_cache
from app.graph import rag_graph
from app.graph.turn import (
    CacheOutcome,
    HistoryMessage,
    Source,
    TurnInput,
    TurnResult,
)
from app.services.retrieve_from_qdrant import QueryEmbedder
from app.services.semantic_cache import CacheOptions
from tests.helpers import CHUNKS, ToolChatModel, search


class FakeReranker:
    model = "test"

    def __init__(self):
        self.wait_calls = 0

    async def wait(self):
        self.wait_calls += 1

    async def rerank(self, query, chunks, top_n, min_score=None):
        return [
            {**chunk, "retrieval_score": chunk["score"], "score": 0.8}
            for chunk in chunks[:top_n]
        ]


class _Harness:
    def __init__(self, client, reranker):
        self.client = client
        self.reranker = reranker

    def build_graph(self, **kwargs):
        llm = ToolChatModel(
            responses=[
                search("benchmark query", content=""),
                AIMessage(content="Generated answer [1]."),
            ]
        )
        return rag_graph.build_rag_graph(
            QueryEmbedder(),
            self.client,
            llm,
            self.reranker,
            use_images=False,
            **kwargs,
        )

    def item(self, case_id, expected, seed_query, probe_query, condition=None, group=None):
        return SimpleNamespace(
            id=case_id,
            metadata={"id": case_id, "category": "cache", "group": group},
            expected_output=expected,
            input={
                "seed_query": seed_query,
                "probe_query": probe_query,
                "condition": condition,
            },
        )

    async def run_case(self, item):
        axes = {}

        def embed_query(query, embedder=None):
            axis = axes.setdefault(query, len(axes))
            dense = [0.0] * 1024
            dense[axis] = 1.0
            return {"dense": dense, "sparse": {"1": 0.5}}

        with (
            patch(
                "app.graph.rag_graph.embed_query",
                side_effect=embed_query,
            ),
            patch(
                "app.graph.rag_graph.retrieve_top_k",
                side_effect=lambda **kw: copy.deepcopy(CHUNKS),
            ),
            patch.object(
                evaluate_cache,
                "CallbackHandler",
                return_value=BaseCallbackHandler(),
            ),
        ):
            task = evaluate_cache.make_task(
                self.build_graph,
                self.client,
                CacheOptions(),
                5,
                [item],
                self.reranker,
            )
            return await task(item=item)


@pytest.fixture
async def harness():
    telemetry = patch("app.graph.rag_graph.get_client")
    telemetry.start()
    propagation = patch(
        "app.graph.rag_graph.propagate_attributes",
        side_effect=lambda **kw: nullcontext(),
    )
    propagation.start()
    client = QdrantClient(":memory:")
    reranker = FakeReranker()
    try:
        yield _Harness(client, reranker)
    finally:
        client.close()
        propagation.stop()
        telemetry.stop()


async def test_invoke_uses_typed_turn_and_preserves_timing():
    result = TurnResult(
        answer="Typed answer",
        sources=[Source(chunk_id="c1", text="Evidence")],
        cache_outcome=CacheOutcome(
            status="hit", score=0.99, write_status="skipped"
        ),
    )

    class FakeGraph:
        def __init__(self):
            self.calls = []

        async def run_turn(self, turn, config=None):
            self.calls.append((turn, config))
            return result

    graph = FakeGraph()
    reranker = SimpleNamespace(wait=AsyncMock())
    handler = BaseCallbackHandler()
    with (
        patch.object(
            evaluate_cache, "CallbackHandler", return_value=handler
        ),
        patch(
            "app.cache.evaluate_cache.time.perf_counter",
            side_effect=[10.0, 10.25],
        ),
    ):
        output, elapsed_ms = await evaluate_cache.invoke(
            graph,
            "question",
            [{"role": "user", "content": "Earlier"}],
            3,
            "probe",
            reranker,
        )

    assert output is result
    assert elapsed_ms == pytest.approx(250.0)
    reranker.wait.assert_awaited_once()
    (turn, config), = graph.calls
    assert isinstance(turn, TurnInput)
    assert turn.query == "question"
    assert turn.top_k == 3
    assert len(turn.history) == 1
    assert isinstance(turn.history[0], HistoryMessage)
    assert turn.history[0].role == "user"
    assert turn.history[0].content == "Earlier"
    assert config["run_name"] == "probe"
    assert config["callbacks"] == [handler]


async def test_exact_hit_and_mismatched_hit_verdicts(harness):
    passed = await harness.run_case(
        harness.item("hit-1", "hit", "same question", "same question")
    )
    assert passed["verdict"] == "passed"
    assert passed["observed"] == "hit"
    assert passed["seed_write_status"] == "written"
    assert passed["seed_skip_reason"] is None
    assert passed["skip_reason"] is None
    assert passed["cache_score"] >= 0.985
    assert "cache_on_ms" in passed
    assert "cache_off_ms" in passed

    failed = await harness.run_case(
        harness.item("hit-2", "hit", "first question", "different question")
    )
    assert failed["verdict"] == "failed"
    assert failed["observed"] == "miss"


async def test_exact_miss_boundary_and_guardrail_verdicts(harness):
    missed = await harness.run_case(
        harness.item("miss-1", "miss", "seed question", "probe question")
    )
    assert missed["verdict"] == "passed"
    assert missed["observed"] == "miss"
    assert missed["seed_write_status"] == "written"

    boundary_miss = await harness.run_case(
        harness.item("boundary-1", "boundary", "seed question", "probe question")
    )
    assert boundary_miss["verdict"] == "observed"
    assert boundary_miss["observed"] == "miss"

    boundary_hit = await harness.run_case(
        harness.item("boundary-2", "boundary", "same question", "same question")
    )
    assert boundary_hit["verdict"] == "observed"
    assert boundary_hit["observed"] == "hit"

    guardrail = await harness.run_case(
        harness.item(
            "guardrail-1",
            "hit",
            "unused seed",
            "unused probe",
            group="guardrail",
        )
    )
    assert guardrail["verdict"] == "unsupported"
    assert "cache_on_ms" not in guardrail


async def test_expired_version_and_followup_cases(harness):
    expired = await harness.run_case(
        harness.item(
            "expired-1",
            "miss",
            "same question",
            "same question",
            condition={"advance_clock_days": 8},
        )
    )
    assert expired["verdict"] == "passed"
    assert expired["observed"] == "miss"

    version_changed = await harness.run_case(
        harness.item(
            "version-1",
            "miss",
            "same question",
            "same question",
            condition={"cache_version_changed": True},
        )
    )
    assert version_changed["verdict"] == "passed"
    assert version_changed["observed"] == "miss"

    follow_up = await harness.run_case(
        harness.item(
            "followup-1",
            "miss",
            "same question",
            "same question",
            condition={"has_history": True},
        )
    )
    assert follow_up["verdict"] == "passed"
    assert follow_up["observed"] == "skipped"
    assert follow_up["skip_reason"] == "follow_up"


async def test_cache_read_error_and_empty_seed_skip(harness):
    read_error = await harness.run_case(
        harness.item(
            "read-error-1",
            "miss_no_error",
            "same question",
            "same question",
            condition={"cache_read_error": True},
        )
    )
    assert read_error["verdict"] == "passed"
    assert read_error["observed"] == "error"

    empty_seed = await harness.run_case(
        harness.item(
            "empty-seed-1",
            "miss",
            "empty seed question",
            "probe question",
            condition={"seed_condition": {"force_empty_retrieval": True}},
        )
    )
    assert empty_seed["verdict"] == "passed"
    assert empty_seed["seed_write_status"] == "skipped"
    assert empty_seed["seed_skip_reason"] == "no_chunks"
    assert empty_seed["observed"] == "miss"


async def test_make_task_reads_typed_cache_outcomes_and_answer(harness):
    sources = [Source(chunk_id="c1", paper_id="p1", text="Evidence")]
    seed_result = TurnResult(
        answer="Seed answer [1].",
        sources=sources,
        cache_outcome=CacheOutcome(status="miss", write_status="written"),
    )
    probe_results = {
        "cache_on": TurnResult(
            answer="Seed answer [1].",
            sources=sources,
            cache_outcome=CacheOutcome(
                status="hit", score=0.99, write_status="skipped"
            ),
        ),
        "cache_off": TurnResult(
            answer="Seed answer [1].",
            sources=sources,
            cache_outcome=CacheOutcome(
                status="skipped",
                write_status="skipped",
                skip_reason="disabled",
            ),
        ),
    }
    seen_histories = []

    async def fake_invoke(graph, query, history, top_k, phase, reranker):
        seen_histories.append((phase, history))
        result = seed_result if phase == "seed" else probe_results[phase]
        return result, 1.0

    item = harness.item(
        "typed-1",
        "miss",
        "seed question",
        "probe question",
        condition={"has_history": True},
    )
    # Follow-up expects skipped/follow_up, so use a matching typed probe.
    probe_results["cache_on"] = TurnResult(
        answer="Seed answer [1].",
        sources=sources,
        cache_outcome=CacheOutcome(
            status="skipped", write_status="skipped", skip_reason="follow_up"
        ),
    )
    with patch.object(
        evaluate_cache, "invoke", side_effect=fake_invoke
    ):
        task = evaluate_cache.make_task(
            harness.build_graph,
            harness.client,
            CacheOptions(),
            5,
            [item],
            harness.reranker,
        )
        output = await task(item=item)

    assert output["verdict"] == "passed"
    assert output["observed"] == "skipped"
    assert output["skip_reason"] == "follow_up"
    assert output["seed_write_status"] == "written"
    assert output["seed_skip_reason"] is None
    cache_on_history = next(
        history for phase, history in seen_histories if phase == "cache_on"
    )
    assert cache_on_history == [
        {"role": "user", "content": "seed question"},
        {"role": "assistant", "content": "Seed answer [1]."},
    ]
