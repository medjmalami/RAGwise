# Indexing a paper collection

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
