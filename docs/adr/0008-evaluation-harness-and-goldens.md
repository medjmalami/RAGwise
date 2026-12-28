# Evaluation harness, Langfuse uploads, and synthetic goldens

## RAGAS evaluation

`JUDGE_EXTRA_BODY` accepts optional JSON merged into the judge request so providers that inline reasoning can have thinking suppressed (for example with `reasoning_effort: minimal`). `ResponseRelevancy` needs an embedding model; the default is BGE-M3 from the local Hugging Face cache. `EvalCohereReranker` sets Cohere retries to zero because the request pacer spaces every rerank call by at least six seconds, keeping runs within ten graph invocations and ten rerank requests per minute even when items run concurrently. Each paced rerank must correspond to at most one API request. Run tags are placed under `metadata.langfuse_tags` so they are filterable in the Langfuse traces table. Evaluator outputs keep contexts as text because the RAGAS judge is text-only, and include image references as paths only in source and image order.

Items whose answer came from the rerank or image fallback are skipped rather than scored because that answer does not represent the run's configuration. Items without a reference answer are skipped; when no contexts were retrieved, context precision and recall are reported as zero. A metric failure or NaN logs a warning and omits that metric rather than failing the item. The harness checks the judge before loading the graph so configuration errors fail fast.

## DeepEval conversational evaluation

The script defers application and service imports until after argument parsing so `--help` works without loading models or clients, and adds both `app/deepeval/` and `backend/` to `sys.path` so it can be run directly from either directory. `item_id` uses metadata `golden_id`, then the Langfuse dataset item id, and otherwise falls back to a truncated SHA-256 of the input so local tests using simple mappings remain deterministic.

The evaluation task wraps the complete simulation in Langfuse `propagate_attributes` so the experiment item trace becomes the parent of every graph callback and `session_id` groups all turns as one conversation. The simulator runs with `max_concurrent=1` because Langfuse controls item-level concurrency and each simulator handles only one golden. Exceptions are captured per item and per turn: failures are recorded as failed outputs and zero scores in item metadata, preserving the item and allowing the experiment to continue. The contextual relevancy metric is instantiated once per item because DeepEval stores score and reason on the metric object and Langfuse can evaluate items concurrently.

## Golden generation

Personas are rotated per batch rather than varied inside a single prompt because each scenario generation call is independent; without rotation every call would reuse the default persona. Persona choice also carries goal variety, such as engineer for deployment decisions, developer for implementation, and reviewer for critique.

Candidate scanning uses cheap checks on light payload fields in both scans and neighbor searches. Content-floor checks run only when text is available; the scan path retains textless eligible chunks so the neighbor path can filter them later. Neighbor search excludes the anchor itself, uses one chunk per distinct other paper in multi-paper mode, deduplicates by content hash, drops candidates above the maximum cosine score as near-duplicate boilerplate, and applies the prose filter. Cosine score statistics are split by single-paper and multi-paper contexts because same-paper adjacent prose and cross-paper related topics use different min/max thresholds.

For single-paper contexts, DeepEval often leaves `used_source_files` empty when `target_files=1`; since the scenario necessarily used the context's single paper, the generator fills it from the context. The minimum-papers filter is per context type: single-paper rows require one paper and multi-paper rows require `--min-papers-used`. Context chunks are trimmed to papers the scenario actually used so the row context matches the rubric and `n_papers_used` stays accurate. Final row selection uses a separate random stream seeded with `seed + 1`, preserving the requested single/multi ratio and topping up from leftovers when one quota is short.

## Langfuse dataset uploads and checks

The goldens pre-flight check uses a soft per-item metadata size budget of 200,000 bytes because Langfuse caps an item near 512 KB once input, expected output, and metadata are combined; warnings let the user decide whether to truncate context chunks.

Uploaders read CSV columns as Python objects and replace NaN values with `None` so httpx's strict JSON encoder (`allow_nan=False`) never sees NaN or infinity. List columns stored as JSON by DeepEval are parsed up front so malformed values fail before any upload starts. Empty list values are kept in metadata because they are structural, while other `None` metadata values are dropped. The semantic-cache test set uploader assigns stable item ids scoped to the Langfuse dataset id with `uuid5` so rerunning the upload upserts instead of duplicating items.
