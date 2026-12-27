"""
Evaluate the RAG graph on a Langfuse dataset (testset) with RAGAS and store
the scores in Langfuse.

The generator comes from the app's LLM settings (.env, via build_llms()), so
the eval exercises the same client as production. The judge is any
OpenAI-compatible endpoint, set with JUDGE_BASE_URL / JUDGE_API_KEY /
JUDGE_MODEL (defaults: local Ollama's /v1 endpoint).

Built on `Langfuse.run_experiment` (Langfuse Python SDK v4). For every
dataset item it:
    1. runs the RAG graph (retrieve + generate) -> answer + retrieved chunks
    2. scores the sample with 4 RAGAS metrics
    3. attaches the 4 scores to that item's trace / dataset run item

Each run starts at most 10 graph invocations and 10 Cohere rerank requests
per minute, including when evaluating items concurrently.

Usage:
    python -m app.ragas.evaluate_rag --limit 1           # smoke test
    python -m app.ragas.evaluate_rag --run-name v1 --top-k 5
    python -m app.ragas.evaluate_rag --run-name v1-text-only --no-images   # A/B baseline

Requirements:
    pip install ragas langchain-openai langchain-huggingface sentence-transformers \
                langfuse langgraph qdrant-client
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langfuse import Evaluation, Langfuse
from langfuse.langchain import CallbackHandler
from pydantic import SecretStr
from qdrant_client import QdrantClient
from ragas import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from app.config.config import settings
from app.graph.rag_graph import build_rag_graph
from app.graph.turn import TurnInput
from app.services.llm_factory import build_llms
from app.services.rerank import CohereReranker
from app.services.retrieve_from_qdrant import QueryEmbedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("evaluate_rag")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Judge: any OpenAI-compatible endpoint. Defaults to local Ollama's /v1.
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", "http://localhost:11434/v1")
JUDGE_API_KEY = os.environ.get("JUDGE_API_KEY", "ollama")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "minimax-m3.1-flash:cloud")
# Optional JSON, e.g. '{"reasoning_effort": "minimal"}' to keep thinking out of
# the judge's answers on providers that inline it.
JUDGE_EXTRA_BODY = json.loads(os.environ.get("JUDGE_EXTRA_BODY", "null"))
JUDGE_TIMEOUT = float(os.environ.get("JUDGE_TIMEOUT", "120"))
JUDGE_MAX_RETRIES = int(os.environ.get("JUDGE_MAX_RETRIES", "4"))

# ResponseRelevancy needs an embedding model: BGE-M3 from the local HF cache.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda")


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------
def build_judge() -> ChatOpenAI:
    return ChatOpenAI(
        model=JUDGE_MODEL,
        base_url=JUDGE_BASE_URL,
        api_key=SecretStr(JUDGE_API_KEY),
        temperature=0,
        timeout=JUDGE_TIMEOUT,
        max_retries=JUDGE_MAX_RETRIES,
        extra_body=JUDGE_EXTRA_BODY,
    )


def check_judge(judge: ChatOpenAI) -> None:
    """Fail fast if the judge endpoint is down or the model name is wrong."""
    try:
        judge.invoke("Reply with the single word: ok")
    except Exception as exc:  # noqa: BLE001
        log.error(
            "Judge '%s' not reachable at %s: %s", JUDGE_MODEL, JUDGE_BASE_URL, exc
        )
        sys.exit(1)
    log.info("Judge OK  —  %s  (at %s)", JUDGE_MODEL, JUDGE_BASE_URL)


# ---------------------------------------------------------------------------
# Dataset item access
# ---------------------------------------------------------------------------
def _field(item: Any, name: str) -> Any:
    return item[name] if isinstance(item, dict) else getattr(item, name)


# ---------------------------------------------------------------------------
# RAGAS setup
# ---------------------------------------------------------------------------
def build_metrics(judge: ChatOpenAI) -> dict[str, Any]:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": EMBED_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    ragas_llm = LangchainLLMWrapper(judge)
    ragas_emb = LangchainEmbeddingsWrapper(embeddings)

    return {
        "context_precision": LLMContextPrecisionWithReference(llm=ragas_llm),
        "context_recall": LLMContextRecall(llm=ragas_llm),
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_relevancy": ResponseRelevancy(llm=ragas_llm, embeddings=ragas_emb),
    }


# ---------------------------------------------------------------------------
# Experiment task + evaluator
# ---------------------------------------------------------------------------
class RequestPacer:
    """Space request starts at least six seconds apart."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._next_start = 0.0

    async def wait(self) -> None:
        loop = asyncio.get_running_loop()
        async with self._lock:
            now = loop.time()
            while now < self._next_start:
                await asyncio.sleep(self._next_start - now)
                now = loop.time()
            self._next_start = now + 6


class EvalCohereReranker(CohereReranker):
    def __init__(self, api_key: str, model: str) -> None:
        # Each paced rerank must correspond to at most one API request.
        super().__init__(api_key=api_key, model=model, max_retries=0)
        self._pacer = RequestPacer()

    async def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_n: int,
        min_score: float | None = None,
    ) -> list[dict]:
        await self._pacer.wait()
        return await super().rerank(query, chunks, top_n, min_score)


def make_task(graph, top_k: int, use_images: bool):
    pacer = RequestPacer()

    async def task(*, item, **kwargs) -> dict:
        """Run the RAG graph. Output carries the contexts so the evaluator can use them."""
        question = _field(item, "input")
        handler = CallbackHandler()
        await pacer.wait()
        result = await graph.run_turn(
            TurnInput(
                query=question,
                top_k=top_k,
                history=[],
            ),
            config={
                "callbacks": [handler],
                # Trace-level tags: filterable in the Langfuse traces table.
                "metadata": {
                    "langfuse_tags": [
                        "eval",
                        "images:on" if use_images else "images:off",
                    ]
                },
            },
        )
        # Text only: the RAGAS judge is text-only, so contexts stay text.
        # Image references are derived from the canonical source images in
        # source order; paths only (never bytes) so they show up in the output.
        images_used = [
            {
                "n": image.n,
                "chunk_id": source.chunk_id,
                "paper_id": source.paper_id,
                "path": image.path,
            }
            for source in result.sources
            for image in source.images
        ]
        return {
            "answer": result.answer,
            "contexts": [source.text or "" for source in result.sources],
            "paper_ids": [source.paper_id for source in result.sources],
            "rerank_fallback": result.rerank_fallback,
            "images_used": images_used,
            "image_fallback": result.image_fallback,
        }

    return task


def make_evaluator(metrics: dict[str, Any]):
    async def ragas_evaluator(
        *, input, output, expected_output, metadata=None, **kwargs
    ) -> list[Evaluation]:
        if output.get("rerank_fallback"):
            log.warning("Cohere failed for this item, not scoring: %.80s", input)
            return []
        if output.get("image_fallback"):
            # The answer came from the text-only retry, so it doesn't represent
            # this run's configuration (images on).
            log.warning("Image call failed for this item, not scoring: %.80s", input)
            return []
        if not isinstance(expected_output, str) or not expected_output.strip():
            log.warning("skipping item without a reference answer: %.80s", input)
            return []

        contexts: list[str] = output["contexts"]
        if not contexts:
            return [
                Evaluation(
                    name="context_precision", value=0.0, comment="no chunks retrieved"
                ),
                Evaluation(
                    name="context_recall", value=0.0, comment="no chunks retrieved"
                ),
            ]

        sample = SingleTurnSample(
            user_input=input,
            retrieved_contexts=contexts,
            response=output["answer"],
            reference=expected_output,
        )

        evaluations: list[Evaluation] = []
        for name, metric in metrics.items():
            try:
                value = float(await metric.single_turn_ascore(sample))
            except Exception as e:  # noqa: BLE001
                log.warning("metric %s failed on %.60r: %s", name, input, e)
                continue
            if math.isnan(value):
                log.warning("metric %s returned NaN on %.60r", name, input)
                continue
            evaluations.append(
                Evaluation(
                    name=name,
                    value=value,
                    comment=f"ragas, judge={JUDGE_MODEL}",
                )
            )
        return evaluations

    return ragas_evaluator


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(args: argparse.Namespace) -> None:
    # --- Fail fast if the judge is unreachable ------------------------------
    judge = build_judge()
    check_judge(judge)

    langfuse = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )

    # --- RAG graph (same LLM client as main.py) -----------------------------
    log.info(
        "Loading BGE-M3 + Qdrant + generator (%s via %s, images=%s) ...",
        settings.llm_model,
        settings.llm_base_url,
        "on" if args.images else "off",
    )
    embedder = QueryEmbedder()
    embedder.load()
    qdrant = QdrantClient(
        url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        api_key=os.environ.get("QDRANT_API_KEY"),
        prefer_grpc=True,
        grpc_port=6334,
    )
    llms = build_llms()
    reranker = EvalCohereReranker(
        api_key=settings.cohere_api_key,
        model=settings.cohere_rerank_model,
    )
    graph = build_rag_graph(
        embedder=embedder,
        client=qdrant,
        llm=llms.main,
        reranker=reranker,
        use_images=args.images,
        use_cache=args.use_cache,
        cache_options=settings.cache_options(),
    )

    metrics = build_metrics(judge)

    # --- Dataset ------------------------------------------------------------
    dataset = langfuse.get_dataset(args.dataset)
    items = list(dataset.items)
    if args.limit:
        items = items[: args.limit]
    log.info("Dataset '%s': evaluating %d items", args.dataset, len(items))

    try:
        result = langfuse.run_experiment(
            name="ragwise-ragas-eval",
            run_name=args.run_name,
            description="RAGAS: context precision/recall, faithfulness, answer relevancy",
            data=items,
            task=make_task(graph, args.top_k, args.images),
            evaluators=[make_evaluator(metrics)],
            max_concurrency=args.concurrency,
            metadata={
                "top_k": str(args.top_k),
                "judge_model": JUDGE_MODEL,
                "judge_base_url": JUDGE_BASE_URL,
                "generator_model": settings.llm_model,
                "generator_base_url": settings.llm_base_url,
                "embed_model": EMBED_MODEL,
                "use_images": str(args.images),
                "use_cache": str(args.use_cache),
            },
        )

        # --- Summary --------------------------------------------------------
        totals: dict[str, list[float]] = {}
        for r in result.item_results:
            for ev in r.evaluations:
                if isinstance(ev.value, (int, float)):
                    totals.setdefault(ev.name, []).append(float(ev.value))

        print(f"\n=== Averages (run: {result.run_name}) ===")
        for name in (
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevancy",
        ):
            vals = totals.get(name, [])
            avg = sum(vals) / len(vals) if vals else float("nan")
            print(f"{name:20s} {avg:.3f}   (n={len(vals)}/{len(items)})")
        url = getattr(result, "dataset_run_url", None)
        if url:
            print(f"\nDataset run: {url}")
    finally:
        langfuse.flush()
        qdrant.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--dataset", default="ragwise_ragas_testset", help="Langfuse dataset name"
    )
    p.add_argument(
        "--run-name",
        default=None,
        help="Dataset run name (default: auto with timestamp)",
    )
    p.add_argument("--use-cache", action="store_true", help="Opt into semantic caching; disabled for baseline evaluations")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--limit", type=int, default=None, help="Only evaluate the first N items"
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Items processed in parallel. Keep low: the judge makes many calls per item.",
    )
    p.add_argument(
        "--no-images",
        dest="images",
        action="store_false",
        help="Text-only generation (baseline for A/B against image-augmented runs)",
    )
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
