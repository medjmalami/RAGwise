"""Focused checks for the RAGAS and DeepEval turn callers.

Run from backend without external services:
    uv run --locked --no-default-groups --group test pytest -q tests/test_eval_callers.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _example_settings() -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in (BACKEND_ROOT / ".env.example").read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key.strip().upper()] = value
    return values


# Importing the evaluation modules builds Settings, which expects the same
# variables as .env.  Load the tracked example values as placeholders so these
# mock-only checks stay runnable in a clean checkout; no service client is
# contacted.
for _key, _value in _example_settings().items():
    os.environ.setdefault(_key, _value)

from app.deepeval import evaluate_deepeval  # noqa: E402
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


async def test_task_maps_typed_result_and_passes_config():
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

    assert output == {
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
    }

    assert len(graph.calls) == 1
    turn, config = graph.calls[0]
    assert isinstance(turn, TurnInput)
    assert turn.query == "What is RAG?"
    assert turn.top_k == 7
    assert turn.history == []
    assert turn.summary is None
    assert config["callbacks"] == [handler]
    assert config["metadata"]["langfuse_tags"] == ["eval", "images:on"]


async def test_task_uses_images_off_tag_and_maps_empty_sources():
    graph = FakeTurnGraph([_turn_result(answer="Direct answer", sources=[])])
    with (
        patch.object(evaluate_rag, "CallbackHandler", return_value=object()),
        patch.object(evaluate_rag.RequestPacer, "wait", new=AsyncMock()),
    ):
        task = evaluate_rag.make_task(graph, top_k=3, use_images=False)
        output = await task(item={"input": "Hello?"})

    assert output == {
        "answer": "Direct answer",
        "contexts": [],
        "paper_ids": [],
        "rerank_fallback": False,
        "images_used": [],
        "image_fallback": False,
    }
    turn, config = graph.calls[0]
    assert turn.top_k == 3
    assert config["metadata"]["langfuse_tags"] == ["eval", "images:off"]


async def test_evaluator_skips_fallbacks_and_missing_reference():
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
        assert (
            await evaluator(
                input="question",
                output={**base_output, "rerank_fallback": True},
                expected_output="reference",
            )
            == []
        )
        assert (
            await evaluator(
                input="question",
                output={**base_output, "image_fallback": True},
                expected_output="reference",
            )
            == []
        )
        assert (
            await evaluator(
                input="question",
                output=base_output,
                expected_output=" ",
            )
            == []
        )
        no_contexts = await evaluator(
            input="question",
            output={**base_output, "contexts": []},
            expected_output="reference",
        )
    assert [(item.name, item.value) for item in no_contexts] == [
        ("context_precision", 0.0),
        ("context_recall", 0.0),
    ]


class _RecordingPropagation:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    @contextmanager
    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        yield


class _FakeConversationSimulator:
    script: list[str] = []

    def __init__(self, *, model_callback, simulator_model, max_concurrent) -> None:
        self.model_callback = model_callback
        self.using_native_model = False
        self.simulation_cost = None

    async def _a_simulate_single_conversation(
        self, *, golden, max_user_simulations, index
    ):
        turns = []
        for user_input in type(self).script:
            turns.append(SimpleNamespace(role="user", content=user_input, metadata={}))
            turns.append(
                await self.model_callback(input=user_input, thread_id="thread-1")
            )
        return SimpleNamespace(turns=turns)


def _deepeval_args(**overrides):
    args = evaluate_deepeval.parse_args([])
    args.dataset = "eval-dataset"
    args.eval_user_id = "eval-user"
    args.use_images = True
    args.trace = True
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


@pytest.fixture(autouse=True)
def _reset_conversation_simulator_script():
    yield
    _FakeConversationSimulator.script = []


async def _run_deepeval_task(graph, args, script, item=None):
    propagation = _RecordingPropagation()
    handler = object()
    _FakeConversationSimulator.script = list(script)
    with (
        patch(
            "deepeval.simulator.ConversationSimulator",
            _FakeConversationSimulator,
        ),
        patch("langfuse.propagate_attributes", new=propagation),
        patch("langfuse.langchain.CallbackHandler", return_value=handler),
    ):
        task = evaluate_deepeval.make_task(
            graph,
            args,
            simulated_user_model=object(),
            run_name="run-name",
        )
        output = await task(
            item=item
            or {
                "id": "golden-row",
                "input": "Scenario",
                "metadata": {"golden_id": "golden-1"},
            }
        )
    return output, propagation, handler


async def test_task_maps_typed_results_history_and_trace():
    args = _deepeval_args(top_k=4, retries=2)
    graph = FakeTurnGraph(
        [
            _turn_result(
                answer="First answer [1].",
                sources=[
                    Source(
                        chunk_id="c1",
                        paper_id="p1",
                        text="First context",
                        images=[SourceImage(path="p1/figure.png", n=1)],
                    ),
                    Source(
                        chunk_id="c2",
                        paper_id="p2",
                        text="Second context",
                    ),
                ],
                rewritten_query="standalone first",
                rerank_fallback=False,
                image_fallback=True,
            ),
            _turn_result(
                answer="Second answer [2].",
                sources=[
                    Source(
                        chunk_id="c3",
                        paper_id="p3",
                        text="Third context",
                        images=[SourceImage(path="p3/figure.png", n=2)],
                    )
                ],
                rewritten_query="standalone second",
                rerank_fallback=True,
            ),
        ]
    )

    output, propagation, handler = await _run_deepeval_task(
        graph, args, ["First question", "Second question"]
    )

    assert output["status"] == "success"
    assert output["error"] is None
    assert output["conversation_id"] == "run-name:golden-1"
    assert output["golden_id"] == "golden-1"
    assert output["scenario"] == "Scenario"
    assert output["turns"] == [
        {"role": "user", "content": "First question"},
        {
            "role": "assistant",
            "content": "First answer [1].",
            "conversation_id": "run-name:golden-1",
            "retrieval_context": ["First context", "Second context"],
            "chunk_ids": ["c1", "c2"],
            "paper_ids": ["p1", "p2"],
            "rewritten_query": "standalone first",
            "rerank_fallback": False,
            "image_fallback": True,
            "images_used": [
                {
                    "n": 1,
                    "chunk_id": "c1",
                    "paper_id": "p1",
                    "path": "p1/figure.png",
                }
            ],
            "history_len": 0,
        },
        {"role": "user", "content": "Second question"},
        {
            "role": "assistant",
            "content": "Second answer [2].",
            "conversation_id": "run-name:golden-1",
            "retrieval_context": ["Third context"],
            "chunk_ids": ["c3"],
            "paper_ids": ["p3"],
            "rewritten_query": "standalone second",
            "rerank_fallback": True,
            "image_fallback": False,
            "images_used": [
                {
                    "n": 2,
                    "chunk_id": "c3",
                    "paper_id": "p3",
                    "path": "p3/figure.png",
                }
            ],
            "history_len": 2,
        },
    ]

    assert len(graph.calls) == 2
    first_turn, first_config = graph.calls[0]
    second_turn, second_config = graph.calls[1]
    assert isinstance(first_turn, TurnInput)
    assert first_turn.query == "First question"
    assert first_turn.top_k == 4
    assert first_turn.history == []
    assert first_turn.summary is None
    assert first_config["callbacks"] == [handler]
    assert second_config["callbacks"] == [handler]

    assert second_turn.query == "Second question"
    assert second_turn.top_k == 4
    assert second_turn.summary is None
    assert all(isinstance(message, HistoryMessage) for message in second_turn.history)
    assert second_turn.history == [
        HistoryMessage(role="user", content="First question"),
        HistoryMessage(role="assistant", content="First answer [1]."),
    ]

    outer = [
        call
        for call in propagation.calls
        if "max_user_turns" in call.get("metadata", {})
    ]
    assert len(outer) == 1
    assert outer[0]["trace_name"] == "deepeval-conversation"
    assert outer[0]["session_id"] == "run-name:golden-1"
    assert outer[0]["user_id"] == "eval-user"
    assert outer[0]["tags"] == ["rag", "eval-sim", "deepeval"]
    assert outer[0]["metadata"]["golden_id"] == "golden-1"
    assert outer[0]["metadata"]["dataset"] == "eval-dataset"
    assert outer[0]["metadata"]["run_name"] == "run-name"

    turn_calls = [
        call for call in propagation.calls if "turn" in call.get("metadata", {})
    ]
    assert len(turn_calls) == 2
    assert [call["metadata"]["turn"] for call in turn_calls] == ["1", "2"]
    for call in turn_calls:
        assert call["trace_name"] == "deepeval-conversation"
        assert call["session_id"] == "run-name:golden-1"
        assert call["user_id"] == "eval-user"
        assert call["tags"] == ["rag", "eval-sim", "deepeval"]
        assert call["metadata"]["golden_id"] == "golden-1"
        assert call["metadata"]["dataset"] == "eval-dataset"
        assert call["metadata"]["run_name"] == "run-name"
        assert call["metadata"]["top_k"] == "4"
        assert call["metadata"]["use_images"] == "true"
        assert call["metadata"]["simulated"] == "true"


async def test_task_retries_generation_error_then_maps_result():
    args = evaluate_deepeval.parse_args(
        ["--top-k", "4", "--retries", "2", "--no-trace"]
    )
    graph = FakeTurnGraph(
        [
            GenerationError("transient"),
            _turn_result(
                answer="Recovered answer",
                sources=[
                    Source(
                        chunk_id="c9",
                        paper_id="p9",
                        text="Recovered context",
                    )
                ],
                rewritten_query="recovered query",
            ),
        ]
    )
    with patch.object(
        evaluate_deepeval.asyncio, "sleep", new=AsyncMock()
    ) as sleep:
        output, propagation, _handler = await _run_deepeval_task(
            graph, args, ["Retry question"]
        )

    sleep.assert_awaited_once_with(1)
    assert len(graph.calls) == 2
    for turn, config in graph.calls:
        assert turn.query == "Retry question"
        assert turn.top_k == 4
        assert turn.history == []
        assert config is None

    assert output["status"] == "success"
    assert output["error"] is None
    assert len(output["turns"]) == 2
    assistant = output["turns"][1]
    assert assistant["content"] == "Recovered answer"
    assert assistant["retrieval_context"] == ["Recovered context"]
    assert assistant["chunk_ids"] == ["c9"]
    assert assistant["paper_ids"] == ["p9"]
    assert assistant["rewritten_query"] == "recovered query"
    assert not assistant["rerank_fallback"]
    assert not assistant["image_fallback"]
    assert assistant["images_used"] == []
    assert assistant["history_len"] == 0

    turn_calls = [
        call for call in propagation.calls if "turn" in call.get("metadata", {})
    ]
    assert turn_calls == []


async def test_task_records_failure_after_generation_retries_exhausted():
    args = evaluate_deepeval.parse_args(
        ["--top-k", "3", "--retries", "1", "--no-trace"]
    )
    graph = FakeTurnGraph(
        [GenerationError("first"), GenerationError("second")]
    )
    with patch.object(
        evaluate_deepeval.asyncio, "sleep", new=AsyncMock()
    ) as sleep:
        output, _propagation, _handler = await _run_deepeval_task(
            graph, args, ["Failing question"]
        )

    sleep.assert_awaited_once_with(1)
    assert len(graph.calls) == 2
    assert output["status"] == "failed"
    assert "GenerationError: second" in output["error"]
    assert output["turns"] == [
        {"role": "user", "content": "Failing question"},
        {
            "role": "assistant",
            "content": "",
            "conversation_id": "run-name:golden-1",
            "retrieval_context": [],
            "chunk_ids": [],
            "paper_ids": [],
            "rewritten_query": "Failing question",
            "rerank_fallback": True,
            "image_fallback": False,
            "images_used": [],
            "history_len": 0,
        },
    ]


async def test_task_does_not_retry_other_exceptions():
    args = evaluate_deepeval.parse_args(
        ["--top-k", "3", "--retries", "2", "--no-trace"]
    )
    graph = FakeTurnGraph(
        [RuntimeError("unexpected"), _turn_result(answer="Not used")]
    )
    with patch.object(
        evaluate_deepeval.asyncio, "sleep", new=AsyncMock()
    ) as sleep:
        output, _propagation, _handler = await _run_deepeval_task(
            graph, args, ["Other question"]
        )

    sleep.assert_not_awaited()
    assert len(graph.calls) == 1
    assert output["status"] == "failed"
    assert "RuntimeError: unexpected" in output["error"]
    assistant = output["turns"][1]
    assert assistant["content"] == ""
    assert assistant["rewritten_query"] == "Other question"
    assert assistant["rerank_fallback"]
    assert not assistant["image_fallback"]
    assert assistant["retrieval_context"] == []
    assert assistant["images_used"] == []


def _run_help(*command: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{BACKEND_ROOT}{os.pathsep}{existing}" if existing else str(BACKEND_ROOT)
    )
    return subprocess.run(
        [sys.executable, *command, "--help"],
        cwd=BACKEND_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_ragas_module_help_imports_cleanly():
    result = _run_help("-m", "app.ragas.evaluate_rag")
    assert result.returncode == 0, result.stderr
    assert "--dataset" in result.stdout
    assert "--top-k" in result.stdout
    assert "--no-images" in result.stdout


def test_deepeval_module_and_direct_help_import_cleanly():
    module_result = _run_help("-m", "app.deepeval.evaluate_deepeval")
    assert module_result.returncode == 0, module_result.stderr
    assert "--retries" in module_result.stdout
    assert "--top-k" in module_result.stdout
    assert "--no-images" in module_result.stdout

    direct_result = _run_help(
        str(BACKEND_ROOT / "app" / "deepeval" / "evaluate_deepeval.py")
    )
    assert direct_result.returncode == 0, direct_result.stderr
    assert "--top-k" in direct_result.stdout
