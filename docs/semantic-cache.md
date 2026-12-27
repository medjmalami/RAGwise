# Semantic response cache

Serving enables a shared first-question cache in `ragwise_cache`. Follow-ups
(including summary-only history) bypass it. Hits restore the answer, ordered
canonical sources (with always-present `images` plus additive `retrieval_score`
and `hybrid_rank` fields), and image references through the same SSE protocol,
then save a normal conversation turn. Answers with no sources, a failed retrieval, reranking or
image fallback, an empty answer, or common abstention phrases are not cached;
writes are also skipped when no cached embedding is available. Abstention
detection is heuristic. Cached entries are validated on read, and malformed
payloads or missing image files are treated as misses.

Configure these optional values in `backend/.env`:

| Variable                         | Default         | Purpose                                        |
| -------------------------------- | --------------- | ---------------------------------------------- |
| `SEMANTIC_CACHE_ENABLED`         | `true`          | Enable caching for the serving endpoint        |
| `SEMANTIC_CACHE_COLLECTION`      | `ragwise_cache` | Separate Qdrant collection                     |
| `SEMANTIC_CACHE_THRESHOLD`       | `0.985`         | Minimum dense cosine similarity                |
| `SEMANTIC_CACHE_TTL_SECONDS`     | `604800`        | Seven-day expiry from write time               |
| `SEMANTIC_CACHE_TIMEOUT_SECONDS` | `2`             | Cache I/O timeout, excluding embedding         |
| `SEMANTIC_CACHE_CORPUS_VERSION`  | `1`             | Bump after reindexing or changing image assets |

A benchmark sweep found that a `0.92` threshold produced both false hits and false misses. Raising the threshold to `0.985` removed the false hits at the cost of additional false misses, the preferred tradeoff for this application; see [Semantic cache results](#semantic-cache-results).

Model, prompt, reranker, image-mode, and retrieval-setting changes isolate cache
entries automatically. Corpus changes require the explicit version bump above.
Expired entries are excluded during lookup and deleted at startup and hourly.
Cache errors fall back to normal processing; startup failure disables caching
until the next backend restart. The cache shares Qdrant availability with the
corpus, so an outage that also prevents retrieval can leave a research answer without evidence.

Startup ensures the cache collection and indexes. To provision manually, run
`uv run python scripts/init_qdrant.py --skip-main` from `backend/` (this script
reads exported environment variables, not `.env`). It also supports
`--purge-expired`. Existing collections are never recreated.

`build_rag_graph` defaults to `use_cache=False`. Both RAGAS and DeepEval retain
uncached evaluation baselines; pass `--use-cache` only for explicit cache
experiments, after provisioning the collection. Serving opts in separately.

Run focused regression checks from `backend/`:
`uv run --locked --no-default-groups --group test pytest tests/test_semantic_cache.py`.

## Semantic cache benchmark

From `backend/`, upload the checked-in cases (reruns upsert by stable item ID), then run the benchmark against the `ragwise_cache_testset` dataset:

```bash
uv run python -m app.cache.upload_testset_langfuse
uv run python -m app.cache.evaluate_cache --limit 1
uv run python -m app.cache.evaluate_cache --run-name cache-benchmark
```

The uploader takes an optional JSONL path and supports `--dataset-name` and `--description`. Use `--dataset` to select another Langfuse dataset. The benchmark uses the app's RAG graph and requires the indexed Qdrant corpus, configured model services, and Langfuse credentials.

Each non-guardrail case starts with a temporary Qdrant collection. A seed invocation runs the cached graph (expected to miss, then write); the cache-off probe bypasses the cache, while the cache-on probe reads from it with writes disabled. The script times the same probe with caching on and off, alternates which timed probe runs first, and deletes the temporary collection after each case. Guardrail cases are reported as unsupported without creating a collection. Langfuse records the expected outcome, actual cache status, verdict, and timings. The run summary compares mean probe latency for observed hits and misses separately.

Cases and probes run sequentially. The benchmark and DeepEval wait 6.1 seconds before each graph invocation by default (one turn can still issue up to three rerank requests), while RAGAS paces each rerank call. Set `--rerank-interval` to adjust the spacing. Probe timings exclude the pacing delay.

The checked-in 50-case dataset uses `hit`, `miss`, and `miss_no_error` expectations, with one guardrail-group case reported as unsupported. A `boundary` expectation records an observation when the observed status is a hit or miss and fails otherwise. The command exits with status 1 if a case fails, setup or cleanup fails, or the run is incomplete.

In Langfuse's experiment comparison table, select `cache_observed` under **Layout** to see the probe's cache status per case alongside **Expected Output**. Select `cache_verdict` to see the benchmark verdict in the same table.

## Semantic cache results

The cache benchmark was first run at the `0.92` cosine threshold. It produced both false hits (cases expected to miss but served from cache) and false misses (cases expected to hit but regenerated). Raising `SEMANTIC_CACHE_THRESHOLD` to `0.985` eliminated the false hits while leaving some false misses, which is the intended tradeoff: a false hit returns a cached answer for a different question and is worse for the application than a false miss, which only costs latency. The code default and deployed configuration therefore both use `0.985`.
