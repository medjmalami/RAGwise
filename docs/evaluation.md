# Evaluation

The semantic cache benchmark and results are documented in [semantic-cache.md](semantic-cache.md).

## RAGAS evaluation

`backend/app/ragas/evaluate_rag.py` evaluates a Langfuse dataset with the RAG graph and RAGAS metrics. The generator uses the configured `LLM_*` client (Ollama in the default setup), the judge defaults to Ollama, BGE-M3 embeddings serve answer relevancy, and the run and scores are recorded in Langfuse. The default dataset name is `ragwise_ragas_testset`; override it with `--dataset`.

Create and upload a testset in this order. Run the commands from `backend/` with the required backend settings configured as described in [Local setup](../README.md#local-setup):

1. Build the knowledge graph from Qdrant chunks:

   ```bash
   uv run python -m app.ragas.generate_knowledge_graph
   ```

   This script reads up to 1,000 records from the local `ragwise_arxiv` collection at `http://localhost:6333` (it does not read `QDRANT_URL`), samples up to 200, and skips records without text. It applies RAGAS default transforms, saves `knowledge_graph.json`, and also requests a 10-item `ragas_test_set.csv`, which can contain fewer rows if some samples fail.

2. Generate the evaluation CSV from that graph. This command requests 100 items; generation can return fewer if some samples fail:

   ```bash
   uv run python -m app.ragas.generate_testset \
     --kg-path knowledge_graph.json \
     --output-csv testset.csv \
     --testset-size 100
   ```

   The script's options and defaults are `--kg-path` (`knowledge_graph.json`), `--output-csv` (`testset.csv`), `--testset-size` (`10`), `--model` (`gemma4:31b-cloud`), `--ollama-base-url` (`http://localhost:11434`), `--embedding-model` (`BAAI/bge-m3`), `--max-workers` (`3`), `--max-wait` (`90` seconds), and `--max-retries` (`8`). The graph-building stage uses the local Qdrant collection, BGE-M3 embeddings, and Ollama `gemma4:31b-cloud`. The generation stage uses Ollama and BGE-M3.

   The CSV contains generated questions (`user_input`), expected answers (`reference`), and source contexts (`reference_contexts`). The graph builder selects at most 200 chunks; missing or textless payloads can reduce the node count, and relation counts depend on the transforms. The checked-in code does not fix either graph count.

   Optionally validate the CSV with `uv run python -m app.ragas.check_testset_langfuse testset.csv` before uploading.

3. Upload the CSV to Langfuse:

   ```bash
   uv run python -m app.ragas.upload_testset_langfuse \
     testset.csv \
     --dataset-name ragwise_ragas_testset
   ```

   The uploader takes a positional CSV path and supports `--dataset-name` (default `ragwise_ragas_testset`) and `--description` (default `RAGAS-generated testset from arXiv chunk sample`). It requires the Langfuse public key, secret key, and base URL, and checks authentication before creating dataset items. It does not assign stable item IDs, so rerunning the upload adds duplicate items.

Then evaluate the uploaded dataset:

```bash
cd backend
uv run python -m app.ragas.evaluate_rag --limit 1
uv run python -m app.ragas.evaluate_rag --run-name baseline --top-k 5
```

Options include `--dataset` (default `ragwise_ragas_testset`), `--run-name`, `--top-k`, `--limit`, `--concurrency`, `--no-images`, and `--use-cache`. The judge defaults to `minimax-m3.1-flash:cloud` through Ollama's local `/v1` endpoint. Set `JUDGE_MODEL`, `JUDGE_BASE_URL`, and `JUDGE_API_KEY` to use another OpenAI-compatible judge; `JUDGE_EXTRA_BODY`, `JUDGE_TIMEOUT`, and `JUDGE_MAX_RETRIES` tune its requests. Set `EMBED_DEVICE=cpu` when evaluating without CUDA.

## DeepEval conversational evaluation

`backend/app/deepeval/evaluate_deepeval.py` is the unified conversational
workflow. It reads one conversational golden per item from the Langfuse dataset,
simulates the multi-turn conversation against the RAG graph, and stores one
aggregate DeepEval `TurnContextualRelevancyMetric` score on the Langfuse dataset
run. All turns for an item use the same Langfuse session and remain grouped under
the experiment item trace. The local CSV files are not read or written by this
workflow.

The default dataset is `ragwise_deepeval_conversational_goldens`. Generate, validate, and upload goldens before evaluating:

```bash
cd backend
uv run python -m app.deepeval.gen_conversational_goldens
uv run python -m app.deepeval.check_goldens_langfuse conversational_goldens.csv
uv run python -m app.deepeval.upload_goldens_langfuse conversational_goldens.csv
```

The DeepEval uploader does not assign stable item IDs, so rerunning it adds duplicate dataset items.

Then run the evaluator:

```bash
uv run python -m app.deepeval.evaluate_deepeval --limit 1
uv run python -m app.deepeval.evaluate_deepeval --run-name baseline --top-k 5
```

Useful options include `--dataset`, `--run-name`, `--limit`, `--concurrency`,
`--max-user-turns`, `--top-k`, `--no-images`, `--use-cache`, `--model`,
`--ollama-host`, `--judge-model`, `--judge-host`, `--retries`, `--temperature`,
`--judge-temperature`, `--eval-user-id`, and `--no-trace`. The simulated-user
model uses `OLLAMA_MODEL` and `OLLAMA_HOST` by default. The judge defaults to
`minimax-m3.1-flash:cloud`.
Override the judge model with `--judge-model`, `JUDGE_MODEL`, or `OLLAMA_JUDGE_MODEL`.
DeepEval reads the judge host from `JUDGE_OLLAMA_HOST` or `OLLAMA_HOST`. Set
`OLLAMA_API_KEY` when the Ollama endpoint requires bearer authentication.

## Evaluation results

These RAGAS runs trace the pipeline's evolution on the same 100-question synthetic testset; every experiment completed 100 items with zero errors. The `systemPromptFollowingIt` run was a prompt test and is excluded. The runs are split below because the application model and judge changed together after `systemPrompt`; rows across the two tables are not directly comparable.

Runs through `systemPrompt`:

| Run                   | Change                        | App model     | Judge         | Avg latency | Answer relevancy | Context precision | Context recall | Faithfulness |
| --------------------- | ----------------------------- | ------------- | ------------- | ----------: | ---------------: | ----------------: | -------------: | -----------: |
| `ragwise-ragas-eval`  | Naive hybrid dense+sparse RAG | `gemma4:31b`  | `gemma4:31b`  |       1.65s |             0.73 |              0.45 |           0.67 |         0.92 |
| `reranking`           | + Cohere rerank               | `gemma4:31b`  | `gemma4:31b`  |       3.22s |             0.71 |              0.60 |           0.72 |         0.96 |
| `multimodal3`         | + Real images                 | `gemma4:31b`  | `gemma4:31b`  |       3.56s |             0.72 |              0.60 |           0.72 |         0.93 |
| `systemPrompt`        | + Updated system prompt       | `gemma4:31b`  | `gemma4:31b`  |       3.85s |             0.75 |              0.59 |           0.72 |         0.95 |

From `pre-agentic-baseline` onward:

| Run                          | Change                                  | App model                       | Judge                        | Avg latency | Answer relevancy | Context precision | Context recall | Faithfulness |
| ---------------------------- | --------------------------------------- | ------------------------------- | ---------------------------- | ----------: | ---------------: | ----------------: | -------------: | -----------: |
| `pre-agentic-baseline`       | + DeepSeek v4.1 Flash and MiniMax judge | `deepseek-v4.1-flash:1017-cloud` | `minimax-m3.1-flash:cloud`  |       9.76s |             0.59 |              0.79 |           0.71 |         0.95 |
| `ragwise-agentic-baseline`   | + Agentic retrieval loop                | `deepseek-v4.1-flash:1017-cloud` | `minimax-m3.1-flash:cloud`  |       8.07s |             0.56 |              0.77 |           0.71 |         0.95 |
| `systemPromptFollowingIt-V2` | + Revised agent prompt                  | `deepseek-v4.1-flash:1017-cloud` | `minimax-m3.1-flash:cloud`  |       7.77s |             0.73 |              0.73 |           0.75 |         0.96 |

Cohere reranking raised context precision from 0.45 to 0.60 (about 33%), context recall from 0.67 to 0.72 (about 7.5%), and faithfulness from 0.92 to 0.96 (about 4.3%), while answer relevancy moved from 0.73 to 0.71 and latency roughly doubled. The multimodal run added real images for 16 of 100 questions but changed little. One hypothesis is that parsing already supplies figure descriptions, and those descriptions were already part of the context, so passing the images themselves rarely changed the answer. The updated system prompt run raised answer relevancy from 0.72 to 0.75 without moving retrieval metrics much; whether the prompt change itself caused that increase is a hypothesis, since this is a single run.

The switch to the stronger application model and judge coincided with the largest apparent shift: answer relevancy fell to 0.59 and context precision rose to 0.79. The pipeline likely retrieved the same chunks as before, and the change is likely largely judge behavior, since `gemma4:31b` may have scored retrieved chunks more strictly and answer relevancy is judge-dependent. However, the application model and judge changed in the same run, so this does not isolate the judge's effect from the application model's effect. Cross-model rows are therefore not directly comparable. Latency likely rose because the new models run through Ollama Cloud; the agentic rows also make more calls.

TODO: run a controlled comparison that holds the application model fixed and swaps only the judge (or vice versa) to separate judge behavior from application-model behavior.

The agentic pipeline then cut average latency from 9.76s to 8.07s but initially answered worse; a revised system prompt followed. `systemPromptFollowingIt-V2` recovered answer relevancy to 0.73 while keeping context precision at 0.73, recall at 0.75, and faithfulness at 0.96, with context recall the highest in the series and faithfulness tied with the reranking run. Whether the prompt revision caused the recovery is a hypothesis, since the comparison is a single run.

These results come from single runs on a 100-question synthetic testset, so differences of a few points are within noise. The RAGAS results cover single-turn questions only; the DeepEval workflow above exercises multi-turn conversations. The current harness always applies Cohere reranking and skips items that hit rerank or image fallback, so the naive baseline row is historical rather than reproducible as-is.

### DeepEval results

The DeepEval conversational evaluation has been run once, before the pipeline became agentic. Its aggregate `TurnContextualRelevancyMetric` score was **0.62**. This metric judges whether the context retrieved on each turn is relevant to the simulated conversation, so it serves as a proxy for how well the application rewrites follow-up queries. Because the run predates the agentic pipeline and the revised system prompt, treat it as a pre-agentic baseline; a rerun is planned for a current comparison.
