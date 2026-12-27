"""Focused checks for the semantic cache benchmark's typed turn usage.

Run from backend: PYTHONPATH=. .venv/bin/python scripts/test_cache_benchmark.py
"""

import copy
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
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

CHUNKS = [
    {
        "chunk_id": "c1",
        "paper_id": "p1",
        "text": "Evidence",
        "score": 0.9,
        "payload": {},
    }
]


class ToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def search(query="benchmark query"):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "retrieve", "id": uuid4().hex, "args": {"query": query}}
        ],
    )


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


class CacheBenchmarkTests(unittest.IsolatedAsyncioTestCase):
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
        self.client = QdrantClient(":memory:")
        self.reranker = FakeReranker()

    async def asyncTearDown(self):
        self.client.close()

    def build_graph(self, **kwargs):
        llm = ToolChatModel(
            responses=[
                search(),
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

    async def test_invoke_uses_typed_turn_and_preserves_timing(self):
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

        self.assertIs(output, result)
        self.assertAlmostEqual(elapsed_ms, 250.0)
        reranker.wait.assert_awaited_once()
        (turn, config), = graph.calls
        self.assertIsInstance(turn, TurnInput)
        self.assertEqual(turn.query, "question")
        self.assertEqual(turn.top_k, 3)
        self.assertEqual(len(turn.history), 1)
        self.assertIsInstance(turn.history[0], HistoryMessage)
        self.assertEqual(turn.history[0].role, "user")
        self.assertEqual(turn.history[0].content, "Earlier")
        self.assertEqual(config["run_name"], "probe")
        self.assertEqual(config["callbacks"], [handler])

    async def test_exact_hit_and_mismatched_hit_verdicts(self):
        passed = await self.run_case(
            self.item("hit-1", "hit", "same question", "same question")
        )
        self.assertEqual(passed["verdict"], "passed")
        self.assertEqual(passed["observed"], "hit")
        self.assertEqual(passed["seed_write_status"], "written")
        self.assertIsNone(passed["seed_skip_reason"])
        self.assertIsNone(passed["skip_reason"])
        self.assertGreaterEqual(passed["cache_score"], 0.985)
        self.assertIn("cache_on_ms", passed)
        self.assertIn("cache_off_ms", passed)

        failed = await self.run_case(
            self.item("hit-2", "hit", "first question", "different question")
        )
        self.assertEqual(failed["verdict"], "failed")
        self.assertEqual(failed["observed"], "miss")

    async def test_exact_miss_boundary_and_guardrail_verdicts(self):
        missed = await self.run_case(
            self.item("miss-1", "miss", "seed question", "probe question")
        )
        self.assertEqual(missed["verdict"], "passed")
        self.assertEqual(missed["observed"], "miss")
        self.assertEqual(missed["seed_write_status"], "written")

        boundary_miss = await self.run_case(
            self.item("boundary-1", "boundary", "seed question", "probe question")
        )
        self.assertEqual(boundary_miss["verdict"], "observed")
        self.assertEqual(boundary_miss["observed"], "miss")

        boundary_hit = await self.run_case(
            self.item("boundary-2", "boundary", "same question", "same question")
        )
        self.assertEqual(boundary_hit["verdict"], "observed")
        self.assertEqual(boundary_hit["observed"], "hit")

        guardrail = await self.run_case(
            self.item(
                "guardrail-1",
                "hit",
                "unused seed",
                "unused probe",
                group="guardrail",
            )
        )
        self.assertEqual(guardrail["verdict"], "unsupported")
        self.assertNotIn("cache_on_ms", guardrail)

    async def test_expired_version_and_followup_cases(self):
        expired = await self.run_case(
            self.item(
                "expired-1",
                "miss",
                "same question",
                "same question",
                condition={"advance_clock_days": 8},
            )
        )
        self.assertEqual(expired["verdict"], "passed")
        self.assertEqual(expired["observed"], "miss")

        version_changed = await self.run_case(
            self.item(
                "version-1",
                "miss",
                "same question",
                "same question",
                condition={"cache_version_changed": True},
            )
        )
        self.assertEqual(version_changed["verdict"], "passed")
        self.assertEqual(version_changed["observed"], "miss")

        follow_up = await self.run_case(
            self.item(
                "followup-1",
                "miss",
                "same question",
                "same question",
                condition={"has_history": True},
            )
        )
        self.assertEqual(follow_up["verdict"], "passed")
        self.assertEqual(follow_up["observed"], "skipped")
        self.assertEqual(follow_up["skip_reason"], "follow_up")

    async def test_cache_read_error_and_empty_seed_skip(self):
        read_error = await self.run_case(
            self.item(
                "read-error-1",
                "miss_no_error",
                "same question",
                "same question",
                condition={"cache_read_error": True},
            )
        )
        self.assertEqual(read_error["verdict"], "passed")
        self.assertEqual(read_error["observed"], "error")

        empty_seed = await self.run_case(
            self.item(
                "empty-seed-1",
                "miss",
                "empty seed question",
                "probe question",
                condition={"seed_condition": {"force_empty_retrieval": True}},
            )
        )
        self.assertEqual(empty_seed["verdict"], "passed")
        self.assertEqual(empty_seed["seed_write_status"], "skipped")
        self.assertEqual(empty_seed["seed_skip_reason"], "no_chunks")
        self.assertEqual(empty_seed["observed"], "miss")

    async def test_make_task_reads_typed_cache_outcomes_and_answer(self):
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

        item = self.item(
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
                self.build_graph,
                self.client,
                CacheOptions(),
                5,
                [item],
                self.reranker,
            )
            output = await task(item=item)

        self.assertEqual(output["verdict"], "passed")
        self.assertEqual(output["observed"], "skipped")
        self.assertEqual(output["skip_reason"], "follow_up")
        self.assertEqual(output["seed_write_status"], "written")
        self.assertIsNone(output["seed_skip_reason"])
        cache_on_history = next(
            history for phase, history in seen_histories if phase == "cache_on"
        )
        self.assertEqual(
            cache_on_history,
            [
                {"role": "user", "content": "seed question"},
                {"role": "assistant", "content": "Seed answer [1]."},
            ],
        )


if __name__ == "__main__":
    unittest.main()
