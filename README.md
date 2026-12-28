# RAGWise

RAGWise is a research-paper question-answering application. It indexes arXiv papers about retrieval-augmented generation (RAG) — not all of arXiv — retrieves passages from Qdrant, and answers questions with an Ollama vision-capable model. The repository contains a FastAPI backend, a Next.js chat interface, indexing scripts, and RAGAS, DeepEval, and semantic-cache evaluation tooling.

The checked-in `backend/arxiv_rag_metadata.jsonl` contains 3,069 arXiv metadata records selected with the query `(cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.MA) AND (ti:"retrieval augmented" OR ti:"RAG" OR ti:"retrieval-augmented")`, sorted by submission date. The current indexing flow fetches arXiv HTML from `arxiv.org/html`, records unavailable papers, and parses HTML; it does not use an ar5iv fallback or process PDFs. The separate `papersDownload.py` utility can download PDFs, but it is not part of this parsing flow.

## Chat demo

RAGWise answers a question about LIA-RAG with inline citations. The Sources panel shows which paper and passages support the answer.

![RAGWise chat showing the LIA-RAG question, a cited answer, and the open Sources panel](assets/ragwise-chat-citations.png)

Farther down the same answer, figures from the cited paper appear directly in the chat.

![RAGWise chat showing two figures from the cited paper at the end of the answer](assets/ragwise-chat-figures.png)

## Quick start

The minimal local sequence is below. See [Local setup](#local-setup) for environment details, [Indexing a paper collection](#indexing-a-paper-collection) if you need to populate Qdrant, and [Evaluation](#evaluation) for evaluation workflows.

From the repository root, configure both environment files (then edit the values as needed):

```bash
cp .env.example .env
cp backend/.env.example backend/.env
```

Start PostgreSQL and Qdrant from the repository root:

```bash
docker compose up -d postgres qdrant
```

Install backend dependencies and apply migrations from `backend/`:

```bash
cd backend
uv sync
uv run alembic upgrade head
```

With Ollama running and serving `deepseek-v4.1-flash:1017-cloud`, start the API from `backend/`:

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

In a second terminal, start the web app from the repository root:

```bash
cd frontend
bun install
bun run dev -- --port 3001
```

## How it works

### Corpus

The local indexed snapshot contains:

| Stage / storage                                               | Count   |
| ------------------------------------------------------------- | -------: |
| Metadata records in `backend/arxiv_rag_metadata.jsonl`        |   3,069 |
| Papers with HTML available (`arxiv_rag_papers/html/*.html`)   |   2,873 |
| Papers parsed successfully (`.md` and `.docling.json` present) |   2,869 |
| Total chunks (`arxiv_rag_papers/chunks/*/*.chunks.jsonl`)     | 216,631 |
| Points in the `ragwise_arxiv` Qdrant collection               | 216,631 |

Of the 3,069 metadata records, 196 have no HTML on disk and are recorded in `html_failed.jsonl`. Four HTML files have no completed parsed output, and one parsed paper has an empty chunk file. TODO: confirm the metadata snapshot date; git history shows `backend/arxiv_rag_metadata.jsonl` was added in commit `d48cd17` on 2026-08-22, but that date is inferred from the commit, not recorded in the metadata file.

### Indexing RAG papers from arXiv

```text
arXiv HTML and images
  → preprocessing and Docling parsing
  → token-aware chunks with paper and image metadata
  → BGE-M3 dense and sparse embeddings in Qdrant
```

Detailed stages, flags, and paths are in [docs/indexing.md](docs/indexing.md).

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
| `backend/scripts/`               | Qdrant collection provisioning and LLM smoke/probe scripts                                  |
| `backend/tests/`                 | Pytest regression suite, shared fakes, and fixtures                                         |
| `backend/alembic/`               | PostgreSQL schema migrations                                                                |
| `frontend/`                      | Next.js chat and account UI                                                                 |
| `docker-compose.yml`             | Local PostgreSQL and Qdrant services                                                        |
| `docs/`                          | Reference docs for indexing, evaluation, semantic cache, and ADRs                           |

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

Create `backend/.env` from `backend/.env.example`:

```bash
cp backend/.env.example backend/.env
```

Provide the backend settings below. The backend reads `.env` from its current working directory, so run backend commands from `backend/`.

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

The frontend uses `NEXT_PUBLIC_API_URL`, defaulting to `http://localhost:8000`. No frontend env file is required for the local defaults.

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

`POST /answer` accepts `{"query":"..."}` to start a conversation or `{"query":"...","conversation_id":"..."}` to continue one. Its final `done` event contains the saved answer, conversation ID, title, and finalized sources with image references. Sources in `sources` and `done.sources` use the canonical shape `{score, retrieval_score, hybrid_rank, chunk_id, paper_id, text, payload, images}`: `images` is always present (an empty list when the source has no figures), while `retrieval_score` and `hybrid_rank` are additive fields alongside the existing fields; event names and payload envelopes are unchanged.

### Conversation context

The full conversation remains in PostgreSQL, while the model receives recent turns verbatim and a rolling summary of older turns when the estimated context exceeds the trigger. The conversation watermark `summary_upto_message_id` records which message was last folded into that summary.

| Setting                  | Default | Purpose                                         |
| ------------------------ | ------: | ----------------------------------------------- |
| `HISTORY_TRIGGER_TOKENS` |  `5000` | Estimated context size that triggers compaction |
| `HISTORY_TARGET_TOKENS`  |  `2500` | Target size after compacting older turns        |
| `HISTORY_MIN_KEEP_TURNS` |     `3` | Minimum recent turns kept verbatim              |

Token counts are estimates based on message characters and overhead, not counts from the Ollama tokenizer.

### Cited images

Assistant answers display thumbnails for images supplied to the model from cited
sources. Comma-separated citations such as `[1, 2]` link to each source separately.
Thumbnails also appear in the Sources panel and open a full-size viewer.

Image references are saved in message source metadata; no migration or new
environment variable is required. Older messages without recorded image usage
do not display thumbnails. Text-only fallback responses do not claim image usage.
The `done` SSE event includes finalized `sources` with `images: [{path, n}]` (the list is always present and empty for sources without figures).
The authenticated `GET /conversations/{id}/image?path=...` endpoint serves only
images referenced by saved messages in the caller's conversation, beneath the
model's configured image root. Keep the indexed image files available after reload.

## Semantic response cache

Serving enables a shared first-question cache in the `ragwise_cache` collection; follow-ups (including summary-only history) bypass it. Hits restore the answer, ordered sources, and image references through the same SSE protocol, while common abstention phrases and failed fallbacks are not cached. The cache defaults to a `0.985` cosine similarity threshold and shares Qdrant availability with retrieval. See [docs/semantic-cache.md](docs/semantic-cache.md) for configuration, benchmark results, and regression checks.

## Indexing a paper collection

The indexing pipeline is optional if you already have a populated Qdrant collection. It downloads available arXiv HTML and images, preprocesses and parses them with Docling, creates contextualized token-aware chunks, and embeds them with BGE-M3 into Qdrant; generated data lives under `backend/arxiv_rag_papers/` and is ignored by Git. See [docs/indexing.md](docs/indexing.md) for the stage commands, canonical paths, flags, and notes on `papersDownload.py`.

## Evaluation

`backend/app/ragas/evaluate_rag.py` evaluates a Langfuse dataset with the RAG graph and RAGAS metrics, while `backend/app/deepeval/evaluate_deepeval.py` runs a multi-turn conversational DeepEval workflow. The semantic cache benchmark is in `backend/app/cache/evaluate_cache.py`. See [docs/evaluation.md](docs/evaluation.md) for testset preparation, upload, evaluation commands, options, and results, and [docs/semantic-cache.md](docs/semantic-cache.md) for the cache benchmark and results.

## Tests

Backend regression tests live in `backend/tests/` and use pytest; run them from `backend/` with `uv run --locked --no-default-groups --group test pytest` (or `just test` from the repository root). Backend source files disallow explanatory comments (shebangs and tool directives are allowed); run `just lint-comments` from the repository root to check. The frontend citations test runs with `bun test` from `frontend/`. GitHub Actions runs backend tests, frontend tests, and Gitleaks on pull requests and pushes to `main`, and all three checks block merging.

## Development notes

- Contributor workflow, coding conventions, validation guidance, and pull request expectations are documented in [AGENTS.md](AGENTS.md).
- Run Python commands with `backend/` as the working directory; the backend package and its `.env` are resolved from there.
- `uv sync` installs the backend development group (tests plus indexing and evaluation tooling); `uv sync --locked --no-default-groups --group test` installs only runtime and test dependencies.
- The Compose file starts PostgreSQL and Qdrant only. Run Ollama separately. Langfuse can run as a local self-hosted v4 instance or through Langfuse Cloud; `LANGFUSE_BASE_URL` selects the endpoint. See the [official Langfuse self-hosting documentation](https://langfuse.com/self-hosting) for deployment instructions.
- Langfuse configuration is required: the backend settings require its keys and base URL at import, and startup initializes the Langfuse client and trace exporter. The application does not provide a no-Langfuse mode.
- Database migrations are managed by Alembic. Apply them with `uv run alembic upgrade head` from `backend/`.
- The chat frontend is configured for the local backend at port 8000 and local CORS origin at port 3001. If you change either port, update the frontend URL or backend CORS settings accordingly.

## Known limitations

- **HTML-only indexing:** The ingestion flow fetches arXiv HTML from `arxiv.org/html` and has no ar5iv fallback or PDF processing. Papers without available HTML are recorded in `html_failed.jsonl` and skipped; `papersDownload.py` is a separate PDF utility and is not part of the parsing flow.
- **No no-Langfuse mode:** Langfuse keys and base URL are required settings, and startup initializes the Langfuse client and trace exporter.
- **Semantic cache caveats:** Abstention detection is heuristic; the cache shares Qdrant availability with retrieval, so a Qdrant outage can also prevent retrieval; startup cache failure disables caching until the next backend restart; cache writes are skipped when no cached embedding is available; malformed payloads or missing image files are treated as misses; and corpus or image-asset changes require bumping `SEMANTIC_CACHE_CORPUS_VERSION`.
- **CORS origin:** The backend CORS configuration allows only `http://localhost:3001`; changing the frontend port requires updating the backend CORS settings.
- **Approximate context estimates:** Conversation-summary trigger and target token counts are estimates from message characters and overhead, not counts from the Ollama tokenizer.
- **Configuration override path:** `QDRANT_URL` and `QDRANT_API_KEY` are read from the process environment, not `backend/.env`.
- **Evaluation scope and reproducibility:** RAGAS and DeepEval results come from single runs on synthetic data, so small differences are within noise. RAGAS covers single-turn questions only. The current evaluation harness always applies Cohere reranking and skips items that hit rerank or image fallback, so the naive baseline row is historical rather than reproducible as-is. The DeepEval result predates the agentic pipeline and revised prompt. RAGAS and DeepEval Langfuse uploaders do not assign stable item IDs, so rerunning them adds duplicate dataset items.
- **Cited images and figure descriptions:** Parsing with `--no-picture-description` avoids the Gemini request but does not add figure descriptions. Older messages without recorded image usage do not display thumbnails, text-only fallback responses do not claim image usage, and cited images require the indexed image files to remain available after reload.

## License

This project is licensed under the [MIT License](LICENSE).
