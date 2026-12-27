"""Focused checks for the RAGAS and DeepEval turn callers.

Run from backend without external services:
    PYTHONPATH=. .venv/bin/python scripts/test_eval_callers.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

# Importing the evaluation modules builds Settings, which expects the same
# variables as .env.  Placeholders keep these mock-only checks runnable in a
# clean checkout; no service client is contacted.
for _key, _value in {
    "DATABASE_URL": "postgresql+asyncpg://postgres:postgres@localhost:5432/ragwise",
    "LANGFUSE_SECRET_KEY": "langfuse-secret",
    "LANGFUSE_PUBLIC_KEY": "langfuse-public",
    "LANGFUSE_BASE_URL": "http://localhost:3000",
    "COHERE_API_KEY": "cohere-secret",
    "JWT_SECRET": "jwt-secret",
    "OTEL_SERVICE_NAME": "ragwise-tests",
    "LLM_BASE_URL": "http://localhost:11434/v1",
    "LLM_API_KEY": "ollama",
    "LLM_MODEL": "test-model",
}.items():
    os.environ.setdefault(_key, _value)

from app.graph.turn import (  # noqa: E402
    CacheOutcome,
    GenerationError,
    HistoryMessage,
    Source,
    SourceImage,
    TurnInput,
    TurnResult,
)
from app.ragas import evaluate_rag  # noqa: E402

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _turn_result(
    *,
    answer: str = "Answer",
    sources: list[Source] | None = None,
    rewritten_query: str = "rewritten",
    rerank_fallback: bool = False,
    image_fallback: bool = False,
) -> TurnResult:
    return TurnResult(
        answer=answer,
        sources=sources or [],
        rewritten_query=rewritten_query,
        rerank_fallback=rerank_fallback,
        image_fallback=image_fallback,
        cache_outcome=CacheOutcome(status="miss", write_status="skipped"),
    )


class FakeTurnGraph:
    """Typed turn seam that exposes only run_turn, never raw graph methods."""

    def __init__(self, outcomes: list[TurnResult | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[TurnInput, dict | None]] = []

    async def run_turn(self, turn: TurnInput, config=None) -> TurnResult:
        self.calls.append((turn, config))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class RagasEvaluationCallerTests(unittest.IsolatedAsyncioTestCase):
    async def test_task_maps_typed_result_and_passes_config(self):
        sources = [
            Source(
                chunk_id="c1",
                paper_id="p1",
                text="First passage",
                images=[
                    SourceImage(path="p1/figure-1.png", n=1),
                    SourceImage(path="p1/figure-2.png", n=2),
                ],
            ),
            Source(chunk_id="c2", paper_id="p2", text="Second passage"),
            Source(
                chunk_id="c3",
                paper_id="p3",
                text="Third passage",
                images=[SourceImage(path="p3/figure-3.png", n=3)],
            ),
        ]
        result = _turn_result(
            answer="Supported answer [1].",
            sources=sources,
            rewritten_query="What is retrieval augmented generation?",
            rerank_fallback=True,
            image_fallback=True,
        )
        graph = FakeTurnGraph([result])
        handler = object()
        with (
            patch.object(evaluate_rag, "CallbackHandler", return_value=handler),
            patch.object(evaluate_rag.RequestPacer, "wait", new=AsyncMock()),
        ):
            task = evaluate_rag.make_task(graph, top_k=7, use_images=True)
            output = await task(item={"input": "What is RAG?"})

        self.assertEqual(
            output,
            {
                "answer": "Supported answer [1].",
                "contexts": ["First passage", "Second passage", "Third passage"],
                "paper_ids": ["p1", "p2", "p3"],
                "rerank_fallback": True,
                "images_used": [
                    {
                        "n": 1,
                        "chunk_id": "c1",
                        "paper_id": "p1",
                        "path": "p1/figure-1.png",
                    },
                    {
                        "n": 2,
                        "chunk_id": "c1",
                        "paper_id": "p1",
                        "path": "p1/figure-2.png",
                    },
                    {
                        "n": 3,
                        "chunk_id": "c3",
                        "paper_id": "p3",
                        "path": "p3/figure-3.png",
                    },
                ],
                "image_fallback": True,
            },
        )

        self.assertEqual(len(graph.calls), 1)
        turn, config = graph.calls[0]
        self.assertIsInstance(turn, TurnInput)
        self.assertEqual(turn.query, "What is RAG?")
        self.assertEqual(turn.top_k, 7)
        self.assertEqual(turn.history, [])
        self.assertIsNone(turn.summary)
        self.assertEqual(config["callbacks"], [handler])
        self.assertEqual(
            config["metadata"]["langfuse_tags"],
            ["eval", "images:on"],
        )

    async def test_task_uses_images_off_tag_and_maps_empty_sources(self):
        graph = FakeTurnGraph([_turn_result(answer="Direct answer", sources=[])])
        with (
            patch.object(evaluate_rag, "CallbackHandler", return_value=object()),
            patch.object(evaluate_rag.RequestPacer, "wait", new=AsyncMock()),
        ):
            task = evaluate_rag.make_task(graph, top_k=3, use_images=False)
            output = await task(item={"input": "Hello?"})

        self.assertEqual(
            output,
            {
                "answer": "Direct answer",
                "contexts": [],
                "paper_ids": [],
                "rerank_fallback": False,
                "images_used": [],
                "image_fallback": False,
            },
        )
        turn, config = graph.calls[0]
        self.assertEqual(turn.top_k, 3)
        self.assertEqual(
            config["metadata"]["langfuse_tags"],
            ["eval", "images:off"],
        )

    async def test_evaluator_skips_fallbacks_and_missing_reference(self):
        evaluator = evaluate_rag.make_evaluator({})
        base_output = {
            "answer": "answer",
            "contexts": ["context"],
            "paper_ids": ["p1"],
            "rerank_fallback": False,
            "images_used": [],
            "image_fallback": False,
        }
        with patch.object(evaluate_rag.log, "warning"):
            self.assertEqual(
                await evaluator(
                    input="question",
                    output={**base_output, "rerank_fallback": True},
                    expected_output="reference",
                ),
                [],
            )
            self.assertEqual(
                await evaluator(
                    input="question",
                    output={**base_output, "image_fallback": True},
                    expected_output="reference",
                ),
                [],
            )
            self.assertEqual(
                await evaluator(
                    input="question",
                    output=base_output,
                    expected_output=" ",
                ),
                [],
            )
            no_contexts = await evaluator(
                input="question",
                output={**base_output, "contexts": []},
                expected_output="reference",
            )
        self.assertEqual(
            [(item.name, item.value) for item in no_contexts],
            [("context_precision", 0.0), ("context_recall", 0.0)],
        )


if __name__ == "__main__":
    unittest.main()
