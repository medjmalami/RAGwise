"""Focused checks for the typed turn contract and RAG graph facade.

Run from backend: PYTHONPATH=. .venv/bin/python scripts/test_turn_facade.py
"""

import unittest

from app.graph import turn as turn_contract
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
)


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
        self.assertTrue(issubclass(GenerationError, Exception))
        self.assertFalse(hasattr(turn_contract, "RetrievalError"))


if __name__ == "__main__":
    unittest.main()
