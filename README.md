# RAGWise

RAGWise is a research-paper question-answering application. It indexes arXiv papers about retrieval-augmented generation (RAG) — not all of arXiv — retrieves passages from Qdrant, and answers questions with an Ollama vision-capable model. The repository contains a FastAPI backend, a Next.js chat interface, indexing scripts, and RAGAS, DeepEval, and semantic-cache evaluation tooling.

The checked-in `backend/arxiv_rag_metadata.jsonl` contains 3,069 arXiv metadata records selected with the query `(cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.MA) AND (ti:"retrieval augmented" OR ti:"RAG" OR ti:"retrieval-augmented")`, sorted by submission date. The current indexing flow fetches arXiv HTML from `arxiv.org/html`, records unavailable papers, and parses HTML; it does not use an ar5iv fallback or process PDFs. The separate `papersDownload.py` utility can download PDFs, but it is not part of this parsing flow.

## Chat demo

RAGWise answers a question about LIA-RAG with inline citations. The Sources panel shows which paper and passages support the answer.

![RAGWise chat showing the LIA-RAG question, a cited answer, and the open Sources panel](assets/ragwise-chat-citations.png)

Farther down the same answer, figures from the cited paper appear directly in the chat.

![RAGWise chat showing two figures from the cited paper at the end of the answer](assets/ragwise-chat-figures.png)

## How it works

### Indexing RAG papers from arXiv

```text
arXiv HTML and images
  → preprocessing and Docling parsing
  → token-aware chunks with paper and image metadata
  → BGE-M3 dense and sparse embeddings in Qdrant
```

### Answering a chat question

```mermaid
flowchart TD
    Start([Start]) -->|First question with cache enabled| Read[Read cache]
    Start -->|Follow-up or cache disabled| Generate[Generate]
    Read -->|Hit| End([End])
    Read -->|Miss or error| Generate
    Generate -->|Tool call, up to three| Retrieve[Retrieve and accumulate sources]
    Retrieve --> Generate
    Generate -->|First-question answer with cache enabled| Write[Check cache write eligibility]
    Generate -->|Other final answer| End
    Write --> End
```

On a first question, the [semantic cache](#semantic-response-cache) matches the question's dense embedding by cosine similarity. A hit skips generation and retrieval. On a miss or follow-up, the same LLM can answer a conversational request directly or call retrieval up to three times for research questions. Each call has its own search query and optional paper and figure filters. Retrieval reuses the cache lookup embedding when the search query matches the original question exactly.

Qdrant combines the BGE-M3 dense and sparse rankings with reciprocal rank fusion. In chat, each retrieval call sends up to 50 candidates to Cohere, which selects up to five passages; because up to three searches accumulate, one answer can draw on up to 15 unique chunks. If Cohere fails on a call, the backend keeps that call's top five in Qdrant's fused order. Ollama uses the selected passages and available figures (at most three per chunk and six total) to generate a cited answer. If the call with images fails, it retries with text alone.

The backend sends sources and answer text to the UI through Server-Sent Events and emits `done` after saving the turn. PostgreSQL also stores accounts, refresh sessions, and rolling conversation summaries. Langfuse records traces that can be used for evaluation with RAGAS and DeepEval.

## Repository layout

| Path                             | Purpose                                                                                     |
| -------------------------------- | ------------------------------------------------------------------------------------------- |
| `backend/app/main.py`            | FastAPI application and startup initialization                                              |
| `backend/app/auth/`              | Sign-up, sign-in, refresh, logout, and current-user routes                                  |
| `backend/app/conversations/`     | Conversation and message history endpoints                                                  |
| `backend/app/graph/rag_graph.py` | Agent-directed retrieval, reranking, image selection, and generation                        |
| `backend/app/services/`          | Qdrant retrieval, Cohere reranking, semantic cache, conversation summaries, and LLM helpers |
| `backend/indexing/`              | arXiv acquisition, preprocessing, parsing, chunking, and embedding scripts                  |
| `backend/app/ragas/`             | Dataset preparation and RAGAS evaluation utilities                                          |
| `backend/app/deepeval/`          | Conversational golden generation and DeepEval evaluation                                    |
| `backend/app/cache/`             | Semantic-cache testset upload and benchmark                                                 |
| `backend/scripts/`               | Qdrant provisioning and smoke/regression scripts                                            |
| `backend/alembic/`               | PostgreSQL schema migrations                                                                |
| `frontend/`                      | Next.js chat and account UI                                                                 |
| `docker-compose.yml`             | Local PostgreSQL and Qdrant services                                                        |

The HTML, assets, parsed files, chunk files, embedding markers, Qdrant data, and secrets are local runtime data and are not tracked. The metadata JSONL and evaluation inputs are checked in, including the testset CSV, conversational goldens (plus versioned copies), `ragwise_cache_testset.jsonl`, `contexts.jsonl`, and `multiturn_eval_results.csv`.

## Requirements

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/)
- Node.js 20.9 or newer and Bun (or npm)
- Docker with Compose
- An Ollama server accessible at `http://localhost:11434`, with `deepseek-v4.1-flash:1017-cloud` available to it and an active Ollama sign-in for cloud inference
- API credentials for Langfuse and Cohere. Figure descriptions during indexing use `GEMINI_API_KEY` when enabled.
- For evaluation, Ollama also needs `gemma4:31b-cloud` (default testset and simulated-user model) and `minimax-m3.1-flash:cloud` (default judge).

The backend loads BGE-M3 at startup. The initial run downloads model files and can take time; GPU use is automatic when CUDA is available, otherwise the embedder uses CPU.

## Local setup

### 1. Configure environment

At the repository root, copy the Compose settings template:

```bash
cp .env.example .env
```

Set `DB_USER`, `DB_PASSWORD`, and `DB_NAME` for PostgreSQL. The root `.env` is read by Docker Compose.

Create `backend/.env` from `backend/.env.example` and provide the backend settings below. The example file omits required `JWT_SECRET` and `OTEL_SERVICE_NAME`, so add them. The backend reads `.env` from its current working directory, so run backend commands from `backend/`.

| Variable                                                          | Purpose                                                                                                             |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `DATABASE_URL`                                                    | SQLAlchemy async URL, for example `postgresql+asyncpg://postgres:postgres@localhost:5432/ragwise`                   |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Langfuse tracing configuration                                                                                      |
| `COHERE_API_KEY`                                                  | Cohere reranking                                                                                                    |
| `OTEL_SERVICE_NAME`                                               | OpenTelemetry service name                                                                                          |
| `JWT_SECRET`                                                      | Secret used to sign access tokens                                                                                   |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`                        | Set to `http://localhost:11434/v1`, `ollama`, and `deepseek-v4.1-flash:1017-cloud` for the Ollama daemon            |
| `LLM_SUMMARY_MODEL`, `LLM_TITLE_MODEL`                            | Optional overrides. Leave unset to use `LLM_MODEL` for both roles. The main model must support native tool calling. |
| `LLM_THINKING_CONTROL`, `LLM_MAIN_THINKING`                       | Set to `reasoning_effort` and `false` to send `reasoning_effort: "none"` to Ollama                                  |
| `LLM_TOKEN_LIMIT_FIELD`                                           | Selects `max_tokens` instead of `max_completion_tokens` for summary/title clients (the main model is uncapped)      |
| `GEMINI_API_KEY`                                                  | Used for figure descriptions during indexing                                                                        |
| `COHERE_RERANK_MODEL`                                             | Optional; defaults to `rerank-v3.5`                                                                                 |
| `COOKIE_SECURE`                                                   | Optional; defaults to `true`. Set to `false` for local HTTP sign-in cookies.                                        |

`QDRANT_URL` and `QDRANT_API_KEY` are optional; the defaults are `http://localhost:6333` and no API key. They are read from the process environment rather than `backend/.env`, so export them in the shell when overriding. History-summary thresholds and token settings also have defaults in `backend/app/config/config.py`.

### Semantic response cache

Serving enables a shared first-question cache in `ragwise_cache`. Follow-ups
(including summary-only history) bypass it. Hits restore the answer, ordered
sources, and image references through the same SSE protocol, then save a normal
conversation turn. Answers with no sources, a failed retrieval, reranking or
image fallback, an empty answer, or common abstention phrases are not cached;
writes are also skipped when no cached embedding is available. Abstention
detection is heuristic. Cached entries are validated on read, and malformed
payloads or missing image files are treated as misses.

Configure these optional values in `backend/.env`:

| Variable                         | Default         | Purpose                                        |
| -------------------------------- | --------------- | ---------------------------------------------- |
| `SEMANTIC_CACHE_ENABLED`         | `true`          | Enable caching for the serving endpoint        |
| `SEMANTIC_CACHE_COLLECTION`      | `ragwise_cache` | Separate Qdrant collection                     |
| `SEMANTIC_CACHE_THRESHOLD`       | `0.92`          | Minimum dense cosine similarity                |
| `SEMANTIC_CACHE_TTL_SECONDS`     | `604800`        | Seven-day expiry from write time               |
| `SEMANTIC_CACHE_TIMEOUT_SECONDS` | `2`             | Cache I/O timeout, excluding embedding         |
| `SEMANTIC_CACHE_CORPUS_VERSION`  | `1`             | Bump after reindexing or changing image assets |

A benchmark sweep found that the `0.92` default produced both false hits and false misses. Raising the threshold to `0.985` removed the false hits at the cost of additional false misses, the preferred tradeoff for this application; see [Semantic cache results](#semantic-cache-results).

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
`PYTHONPATH=. uv run python scripts/test_semantic_cache.py`.

The frontend uses `NEXT_PUBLIC_API_URL`, defaulting to `http://localhost:8000`. No frontend env file is required for the local defaults.

### 2. Start PostgreSQL and Qdrant

From the repository root:

```bash
docker compose up -d postgres qdrant
```

### 3. Install backend dependencies and migrate the database

```bash
cd backend
uv sync
uv run alembic upgrade head
```

### 4. Start Ollama and the API

Make sure Ollama is running and can serve `deepseek-v4.1-flash:1017-cloud`. Then, from `backend/`:

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API initializes the BGE-M3 embedder and clients for Qdrant, Langfuse, Cohere, and Ollama. Interactive API documentation is available at `http://localhost:8000/docs`.

### 5. Start the web app

In a second terminal, from the repository root:

```bash
cd frontend
bun install
bun run dev -- --port 3001
```

Open `http://localhost:3001`. The backend CORS configuration allows only this exact origin. With npm, use `npm install` and `npm run dev -- --port 3001`.

## Using the application

Create an account or sign in, then ask a question about the indexed RAG papers. Answers stream into the chat with a sources panel showing retrieved passages and arXiv links. Conversations are saved to the signed-in user's account and can be reopened from the sidebar.

The API exposes:

| Route                                                     | Description                                                                                                      |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `POST /auth/signup`, `POST /auth/signin`                  | Create an account or sign in; returns a short-lived access token and sets an HTTP-only refresh cookie            |
| `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` | Refresh or end a session and inspect the current account                                                         |
| `POST /answer`                                            | Authenticated question endpoint; returns an SSE stream with title, sources, token, reset, done, and error events |
| `GET /conversations`                                      | List the user's conversations with cursor pagination                                                             |
| `GET /conversations/{conversation_id}`                    | Read a conversation and its messages with pagination                                                             |
| `GET /conversations/{conversation_id}/image?path=...`     | Serve an image referenced by a saved message in the caller's conversation                                        |

`POST /answer` accepts `{"query":"..."}` to start a conversation or `{"query":"...","conversation_id":"..."}` to continue one. Its final `done` event contains the saved answer, conversation ID, title, and finalized sources with image references.

### Conversation context

The full conversation remains in PostgreSQL, while the model receives recent turns verbatim and a rolling summary of older turns when the estimated context exceeds the trigger. The conversation watermark `summary_upto_message_id` records which message was last folded into that summary.

| Setting                  | Default | Purpose                                         |
| ------------------------ | ------: | ----------------------------------------------- |
| `HISTORY_TRIGGER_TOKENS` |  `5000` | Estimated context size that triggers compaction |
| `HISTORY_TARGET_TOKENS`  |  `2500` | Target size after compacting older turns        |
| `HISTORY_MIN_KEEP_TURNS` |     `3` | Minimum recent turns kept verbatim              |

Token counts are estimates based on message characters and overhead, not counts from the Ollama tokenizer.

## Indexing a paper collection

The indexing pipeline is optional if you already have a populated Qdrant collection. Its local working directories live under `backend/arxiv_rag_papers/` and are ignored by Git; embedding resume markers live in `backend/embed_state/`.

Run the stages from `backend/`, in this order. Each stage uses the same canonical directories by default, so no files need to be moved between commands:

```bash
# Download available arXiv HTML and image assets into arxiv_rag_papers/
uv run python -m indexing.ingestion

# Clean arXiv page chrome and inline locally downloaded images
uv run python -m indexing.preprocess

# Parse preprocessed HTML into Docling documents (needs GEMINI_API_KEY unless disabled)
uv run python -m indexing.parser

# Create contextualized, token-aware chunks
uv run python -m indexing.chunker \
  --tokenizer BAAI/bge-m3 \
  --max-tokens 512

# Embed chunks and upsert dense and sparse vectors to Qdrant
uv run python -m indexing.embeder --collection ragwise_arxiv
```

The canonical locations are `backend/arxiv_rag_papers/html`, `assets`, `preprocessed_html`, `parsed`, and `chunks`; embedding markers are stored in `backend/embed_state`. All indexing stages resolve these defaults from the repository, rather than from the shell's current directory. Ingestion and preprocess have no `--limit` flag and process every metadata record or HTML file present. Parser, chunker, and embedder accept `--limit` for small runs. The parser's `--gemma-model` defaults to `gemma-4-26b-a4b-it` (`gemma-4-31b-it` is also available), and it reads `GEMINI_API_KEY` from `backend/.env`. The embedder also accepts `--device cpu` or `--device cuda`; see each script's `--help` for resumability, batch, and collection options. Parsing with `--no-picture-description` avoids the Gemini request, but figure descriptions will not be added.

`papersDownload.py` is a separate PDF/metadata utility and is not part of this HTML pipeline. It downloads PDFs into `backend/arxiv_rag_papers/` and rewrites `backend/arxiv_rag_metadata.jsonl`, so do not run it as an additional stage. It has no CLI flags; call `main(download_pdfs=True, limit=None)` programmatically to limit a run.

The API and evaluation harness query the `ragwise_arxiv` collection by default. Keep the collection name and embedding model consistent between indexing and serving.

## Evaluation

`backend/app/ragas/evaluate_rag.py` evaluates a Langfuse dataset with the RAG graph and RAGAS metrics. The generator uses the configured `LLM_*` client (Ollama in the default setup), the judge defaults to Ollama, BGE-M3 embeddings serve answer relevancy, and the run and scores are recorded in Langfuse. The default dataset name is `ragwise_ragas_testset`; override it with `--dataset`.

Create and upload a testset in this order. Run the commands from `backend/` with the required backend settings configured as above:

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

### DeepEval conversational evaluation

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

### Semantic cache benchmark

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

### Evaluation results

These RAGAS runs trace the pipeline's evolution on the same 100-question synthetic testset; every experiment completed 100 items with zero errors. Runs through `systemPrompt` used `gemma4:31b` for both the application and the judge. From `pre-agentic-baseline` onward, the application uses `deepseek-v4.1-flash:1017-cloud` and the judge uses `minimax-m3.1-flash:cloud`. The `systemPromptFollowingIt` run was a prompt test and is excluded.

| Run                            | Change                                   | Avg latency | Answer relevancy | Context precision | Context recall | Faithfulness |
| ------------------------------ | ---------------------------------------- | ----------: | ---------------: | ----------------: | -------------: | -----------: |
| `ragwise-ragas-eval`           | Naive hybrid dense+sparse RAG            |     1.6538s |             0.73 |              0.45 |           0.67 |         0.92 |
| `reranking`                    | + Cohere rerank                          |     3.2212s |             0.71 |              0.60 |           0.72 |         0.96 |
| `multimodal3`                  | + Real images                            |     3.5607s |             0.72 |              0.60 |           0.72 |         0.93 |
| `systemPrompt`                 | + Updated system prompt                  |     3.8487s |             0.75 |              0.59 |           0.72 |         0.95 |
| `pre-agentic-baseline`         | + DeepSeek v4.1 Flash and MiniMax judge  |     9.7591s |             0.59 |              0.79 |           0.71 |         0.95 |
| `ragwise-agentic-baseline`     | + Agentic retrieval loop                 |     8.0744s |             0.56 |              0.77 |           0.71 |         0.95 |
| `systemPromptFollowingIt-V2`   | + Revised agent prompt                   |     7.7666s |             0.73 |              0.73 |           0.75 |         0.96 |

Cohere reranking raised context precision by about 33%, context recall by about 7%, and faithfulness by about 4%, while answer relevancy moved from 0.73 to 0.71 and latency roughly doubled. The multimodal run added real images for 16 of 100 questions but changed little: parsing already supplies figure descriptions, and those descriptions were already part of the context, so passing the images themselves rarely changed the answer. The updated system prompt lifted answer relevancy to 0.75 without moving retrieval metrics much.

The switch to the stronger application model and judge caused the largest apparent shift: answer relevancy fell to 0.59 and context precision rose to 0.79. The pipeline retrieved the same chunks as before; the change is largely judge behavior, since `gemma4:31b` scored retrieved chunks more strictly and answer relevancy is judge-dependent. Cross-model rows are therefore not directly comparable, and latency rose because the new models run through Ollama Cloud; the agentic rows also make more calls.

The agentic pipeline then cut average latency from 9.76s to 8.07s but initially answered worse, which led to the revised system prompt: `systemPromptFollowingIt-V2` recovered answer relevancy to 0.73 while keeping context precision at 0.73, recall at 0.75, and faithfulness at 0.96, the best balance in the series.

These results come from single runs on a 100-question synthetic testset, so differences of a few points are within noise. The RAGAS results cover single-turn questions only; the DeepEval workflow above exercises multi-turn conversations. The current harness always applies Cohere reranking and skips items that hit rerank or image fallback, so the naive baseline row is historical rather than reproducible as-is.

### DeepEval results

The DeepEval conversational evaluation has been run once, before the pipeline became agentic. Its aggregate `TurnContextualRelevancyMetric` score was **0.62**. This metric judges whether the context retrieved on each turn is relevant to the simulated conversation, so it serves as a proxy for how well the application rewrites follow-up queries. Because the run predates the agentic pipeline and the revised system prompt, treat it as a pre-agentic baseline; a rerun is planned for a current comparison.

### Semantic cache results

The cache benchmark was first run at the `0.92` cosine threshold. It produced both false hits (cases expected to miss but served from cache) and false misses (cases expected to hit but regenerated). Raising `SEMANTIC_CACHE_THRESHOLD` to `0.985` eliminated the false hits while leaving some false misses, which is the intended tradeoff: a false hit returns a cached answer for a different question and is worse for the application than a false miss, which only costs latency. The deployed configuration therefore uses `0.985`; the code default remains `0.92`.

## Development notes

- Contributor workflow, coding conventions, validation guidance, and pull request expectations are documented in [AGENTS.md](AGENTS.md).
- Run Python commands with `backend/` as the working directory; the backend package and its `.env` are resolved from there.
- The Compose file starts PostgreSQL and Qdrant only. Run Ollama separately. Langfuse can run as a local self-hosted v4 instance or through Langfuse Cloud; `LANGFUSE_BASE_URL` selects the endpoint. See the [official Langfuse self-hosting documentation](https://langfuse.com/self-hosting) for deployment instructions.
- Langfuse configuration is required: the backend settings require its keys and base URL at import, and startup initializes the Langfuse client and trace exporter. The application does not provide a no-Langfuse mode.
- Database migrations are managed by Alembic. Apply them with `uv run alembic upgrade head` from `backend/`.
- The chat frontend is configured for the local backend at port 8000 and local CORS origin at port 3001. If you change either port, update the frontend URL or backend CORS settings accordingly.
## Cited images

Assistant answers display thumbnails for images supplied to the model from cited
sources. Comma-separated citations such as `[1, 2]` link to each source separately.
Thumbnails also appear in the Sources panel and open a full-size viewer.

Image references are saved in message source metadata; no migration or new
environment variable is required. Older messages without recorded image usage
do not display thumbnails. Text-only fallback responses do not claim image usage.
The `done` SSE event includes finalized `sources` with `images: [{path, n}]`.
The authenticated `GET /conversations/{id}/image?path=...` endpoint serves only
images referenced by saved messages in the caller's conversation, beneath the
model's configured image root. Keep the indexed image files available after reload.
