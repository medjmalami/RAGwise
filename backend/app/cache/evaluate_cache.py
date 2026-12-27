"""Benchmark semantic cache behavior and probe latency on a Langfuse dataset."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from statistics import mean
from unittest.mock import patch
from uuid import uuid4

from langfuse import Evaluation, Langfuse
from langfuse.langchain import CallbackHandler
from qdrant_client import QdrantClient

from app.config.config import settings
from app.graph import rag_graph
from app.graph.turn import TurnInput
from app.services.llm_factory import build_llms
from app.services.rerank import CohereReranker
from app.services.retrieve_from_qdrant import QueryEmbedder
from app.services.semantic_cache import SemanticCache, ensure_cache_collection

log = logging.getLogger(__name__)
ONE_DAY = 24 * 60 * 60
DEFAULT_RERANK_INTERVAL_S = 6.1
EXPECTED_LABELS = {"hit", "miss", "boundary", "miss_no_error"}
CONDITIONS = {
    "cache_version_changed": True,
    "cache_read_error": True,
    "has_history": True,
    "seed_condition": {"force_empty_retrieval": True},
}


class FailingReadCache(SemanticCache):
    read_attempted = False

    async def read(self, vector, version, top_k):
        self.read_attempted = True
        raise RuntimeError("Injected cache read failure")


class BenchmarkReranker(CohereReranker):
    def __init__(self, api_key, model, interval_s):
        super().__init__(api_key, model=model)
        self.interval_s = interval_s
        self.last_start = None

    async def wait(self):
        if self.last_start is not None:
            delay = self.last_start + self.interval_s - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def rerank(self, query, chunks, top_n, min_score=None):
        self.last_start = time.monotonic()
        return await super().rerank(query, chunks, top_n, min_score)


def case_condition(condition):
    if condition is None or condition == {}:
        return None, None
    if isinstance(condition, dict) and len(condition) == 1:
        name, value = next(iter(condition.items()))
        if name == "advance_clock_days" and type(value) is int and value >= 0:
            return name, value
        if name in CONDITIONS and value == CONDITIONS[name]:
            return name, value
    raise ValueError(f"Unsupported case condition: {condition!r}")


def age_entry(client, collection, days):
    points, _ = client.scroll(
        collection_name=collection, limit=2, with_payload=True, with_vectors=False
    )
    if len(points) != 1:
        raise RuntimeError(f"Expiry setup requires one seed entry, found {len(points)}")
    point = points[0]
    client.set_payload(
        collection_name=collection,
        points=[point.id],
        payload={
            field: point.payload[field] - days * ONE_DAY
            for field in ("created_at", "expires_at")
        },
        wait=True,
    )


async def invoke(graph, query, history, top_k, phase, reranker):
    turn = TurnInput(query=query, history=history, top_k=top_k)
    config = {"callbacks": [CallbackHandler()], "run_name": phase}
    await reranker.wait()
    start = time.perf_counter()
    result = await graph.run_turn(turn, config=config)
    return result, (time.perf_counter() - start) * 1000


def make_task(build_graph, cache_client, cache_options, top_k, items, reranker):
    baseline = build_graph()
    positions = {item.id: index for index, item in enumerate(items)}

    async def task(*, item, **kwargs):
        metadata = item.metadata or {}
        expected = item.expected_output
        output = {
            "case_id": metadata.get("id", item.id),
            "category": metadata.get("category"),
            "expected": expected,
            "threshold": cache_options.threshold,
        }
        if metadata.get("group") == "guardrail":
            return dict(output, verdict="unsupported", detail="Future guardrail fixture")

        collection = f"ragwise_cache_benchmark_{uuid4().hex}"
        owns_collection = False
        try:
            seed_query = item.input["seed_query"]
            probe_query = item.input["probe_query"]
            if not all(
                isinstance(query, str) and query.strip() for query in (seed_query, probe_query)
            ):
                raise ValueError("Seed and probe must be non-empty strings")
            if not isinstance(expected, str) or expected not in EXPECTED_LABELS:
                raise ValueError(f"Unknown expected label: {expected!r}")
            scenario, condition_value = case_condition(item.input.get("condition"))
            if (scenario == "cache_read_error") != (expected == "miss_no_error"):
                raise ValueError("Cache read failure requires the miss_no_error label")

            if await asyncio.to_thread(cache_client.collection_exists, collection):
                raise RuntimeError(f"Temporary collection already exists: {collection}")
            owns_collection = True
            await asyncio.to_thread(ensure_cache_collection, cache_client, collection)
            options = replace(cache_options, collection=collection)
            cache = SemanticCache(cache_client, options)
            seed_graph = build_graph(use_cache=True, cache=cache)
            force_empty = scenario == "seed_condition"
            retrieval = (
                patch.object(rag_graph, "retrieve_top_k", return_value=[])
                if force_empty else nullcontext()
            )
            with retrieval:
                seed, _ = await invoke(seed_graph, seed_query, [], top_k, "seed", reranker)

            seed_cache = seed.cache_outcome
            output["seed_write_status"] = seed_cache.write_status
            output["seed_skip_reason"] = seed_cache.skip_reason
            if seed_cache.status != "miss":
                raise RuntimeError(f"Seed lookup was {seed_cache.status!r}; expected miss")
            if force_empty:
                if (output["seed_write_status"], output["seed_skip_reason"]) != (
                    "skipped", "no_chunks"
                ):
                    raise RuntimeError("Empty seed retrieval did not skip the write with no_chunks")
            elif output["seed_write_status"] != "written":
                detail = output["seed_skip_reason"] or output["seed_write_status"]
                raise RuntimeError(f"Seed did not write: {detail}")

            history = []
            expected_status = expected
            expected_skip_reason = None
            failing_cache = None
            if scenario == "advance_clock_days":
                await asyncio.to_thread(age_entry, cache_client, collection, condition_value)
            elif scenario == "cache_version_changed":
                cache = SemanticCache(
                    cache_client, replace(options, corpus_version=f"{options.corpus_version}-probe")
                )
            elif scenario == "cache_read_error":
                failing_cache = FailingReadCache(cache_client, options)
                cache = failing_cache
                expected_status = "error"
            elif scenario == "has_history":
                history = [
                    {"role": "user", "content": seed_query},
                    {"role": "assistant", "content": seed.answer},
                ]
                expected_status = "skipped" if expected == "miss" else None
                expected_skip_reason = "follow_up"

            probe = build_graph(use_cache=True, cache=cache, cache_write_enabled=False)
            phases = [("cache_on", probe), ("cache_off", baseline)]
            if positions[item.id] % 2:
                phases.reverse()
            output["first_probe"] = phases[0][0]
            errors = {}
            probe_result = None
            for phase, graph in phases:
                try:
                    result, elapsed_ms = await invoke(
                        graph, probe_query, history, top_k, phase, reranker
                    )
                    output[f"{phase}_ms"] = elapsed_ms
                    if phase == "cache_on":
                        probe_result = result
                    if not (result.answer or "").strip():
                        errors[phase] = "Graph returned an empty answer"
                except Exception as exc:
                    log.exception("%s failed for %s", phase, output["case_id"])
                    errors[phase] = type(exc).__name__

            observed = (
                probe_result.cache_outcome.status if probe_result is not None else None
            )
            reason = (
                probe_result.cache_outcome.skip_reason
                if probe_result is not None
                else None
            )
            output.update(
                observed=observed,
                cache_score=(
                    probe_result.cache_outcome.score
                    if probe_result is not None
                    else None
                ),
                skip_reason=reason,
            )
            if errors:
                output.update(verdict="failed", detail=errors)
            elif expected == "boundary":
                output["verdict"] = "observed" if observed in {"hit", "miss"} else "failed"
            else:
                passed = (
                    observed is not None
                    and observed == expected_status
                    and (expected_skip_reason is None or reason == expected_skip_reason)
                    and (
                        failing_cache is None
                        or (
                            failing_cache.read_attempted
                            and probe_result is not None
                            and bool(probe_result.sources)
                        )
                    )
                )
                output["verdict"] = "passed" if passed else "failed"
        except Exception as exc:
            log.exception("Setup failed for %s", output["case_id"])
            output.update(verdict="setup_failed", detail=str(exc))
        finally:
            if owns_collection:
                try:
                    deleted = await asyncio.to_thread(cache_client.delete_collection, collection)
                    if not deleted and await asyncio.to_thread(
                        cache_client.collection_exists, collection
                    ):
                        raise RuntimeError("Qdrant did not delete the collection")
                except Exception:
                    log.exception("Could not delete temporary collection %s", collection)
                    output.update(verdict="cleanup_failed", cleanup_collection=collection)
        return output

    return task


def score_case(*, output, **kwargs):
    scores = [
        Evaluation(
            name="cache_observed",
            value=output.get("observed") or "not_available",
            data_type="CATEGORICAL",
        ),
        Evaluation(name="cache_verdict", value=output["verdict"], data_type="CATEGORICAL")
    ]
    for name in ("cache_on_ms", "cache_off_ms", "cache_score"):
        if output.get(name) is not None:
            scores.append(Evaluation(name=name, value=output[name]))
    return scores


def summarize(*, item_results, **kwargs):
    outputs = [result.output for result in item_results]
    counts = Counter(output["verdict"] for output in outputs)
    scores = [
        Evaluation(name=f"cache_cases_{verdict}", value=counts[verdict])
        for verdict in ("passed", "failed", "observed", "unsupported", "setup_failed", "cleanup_failed")
    ]
    for outcome in ("hit", "miss"):
        pairs = [
            (output["cache_on_ms"], output["cache_off_ms"])
            for output in outputs
            if output.get("observed") == outcome
            and "cache_on_ms" in output and "cache_off_ms" in output
            and not isinstance(output.get("detail"), dict)
        ]
        if pairs:
            on, off = zip(*pairs)
            scores.extend([
                Evaluation(name=f"{outcome}_samples", value=len(pairs)),
                Evaluation(name=f"{outcome}_mean_cache_on_ms", value=mean(on)),
                Evaluation(name=f"{outcome}_mean_cache_off_ms", value=mean(off)),
                Evaluation(name=f"{outcome}_mean_delta_ms", value=mean(on) - mean(off)),
            ])
    return scores


def run(args):
    options = settings.cache_options()
    langfuse = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    with ExitStack() as resources:
        resources.callback(langfuse.flush)
        items = list(langfuse.get_dataset(args.dataset).items)[: args.limit]
        if not items:
            raise ValueError(f"Langfuse dataset {args.dataset!r} contains no items")
        connection = {
            "url": os.environ.get("QDRANT_URL", "http://localhost:6333"),
            "api_key": os.environ.get("QDRANT_API_KEY"),
        }
        qdrant = QdrantClient(**connection, prefer_grpc=True)
        resources.callback(qdrant.close)
        cache_client = QdrantClient(**connection, timeout=max(1, math.ceil(options.timeout_seconds)))
        resources.callback(cache_client.close)
        embedder = QueryEmbedder()
        embedder.load()
        llms = build_llms()
        reranker = BenchmarkReranker(
            settings.cohere_api_key, settings.cohere_rerank_model, args.rerank_interval
        )
        build_graph = partial(
            rag_graph.build_rag_graph,
            embedder=embedder,
            client=qdrant,
            llm=llms.main,
            reranker=reranker,
            use_images=args.images,
        )
        result = langfuse.run_experiment(
            name="ragwise-cache-benchmark",
            run_name=args.run_name,
            data=items,
            task=make_task(build_graph, cache_client, options, args.top_k, items, reranker),
            evaluators=[score_case],
            run_evaluators=[summarize],
            max_concurrency=1,
            metadata={
                "threshold": str(options.threshold),
                "ttl_seconds": str(options.ttl_seconds),
                "top_k": str(args.top_k),
                "use_images": str(args.images),
                "generator_model": settings.llm_model,
                "rerank_interval_s": str(args.rerank_interval),
            },
        )
        print(result.format())
        failures = {"failed", "setup_failed", "cleanup_failed"}
        return int(len(result.item_results) != len(items) or any(
            item.output["verdict"] in failures for item in result.item_results
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ragwise_cache_testset")
    parser.add_argument("--run-name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-images", dest="images", action="store_false")
    parser.add_argument(
        "--rerank-interval",
        type=float,
        default=DEFAULT_RERANK_INTERVAL_S,
        help="Minimum seconds between rerank requests (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.top_k <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--top-k and --limit must be positive")
    if not math.isfinite(args.rerank_interval) or args.rerank_interval < 0:
        parser.error("--rerank-interval must be finite and non-negative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
