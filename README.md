# rag-docs-assistant

![CI](https://github.com/Aayush401/rag-docs-assistant/actions/workflows/ci.yml/badge.svg)

A production-oriented Retrieval-Augmented Generation (RAG) assistant for querying PDF, Markdown, and plain-text documents with verifiable inline `[n]` citations and explicit out-of-scope refusals. Built with hybrid retrieval (ChromaDB vector search + BM25 fused via Reciprocal Rank Fusion), an optional cross-encoder reranker, Groq primary generation with automatic Gemini fallback, a FastAPI backend, and a Gradio web UI—engineered to fit inside Render's 512 MB free tier.

**Live demo:** https://rag-docs-assistant-7sv0.onrender.com/  
> *Note: The free Render instance sleeps when idle, so the first load can take up to a minute to wake up.*

## Demo

![RAG Docs Assistant Demo](docs/demo.gif)

*(Demo recording placeholder at `docs/demo.gif`.)*

## Features

- **Hybrid Retrieval (Vector + BM25 + RRF):** Combines semantic similarity search in ChromaDB (`BAAI/bge-small-en-v1.5`) with exact keyword matching (`rank_bm25`) using Reciprocal Rank Fusion.
- **Optional Cross-Encoder Reranker:** Supports `cross-encoder/ms-marco-MiniLM-L-6-v2` (`hybrid_rerank` mode) locally and can be toggled off via `RERANKER_ENABLED=false` for low-memory deployments.
- **Grounded Answers & Citations:** Prompts the LLM to answer strictly from retrieved passages and cite sources inline as `[1]`, `[2]` with expandable file, page, score, and snippet cards.
- **Explicit Refusal:** Refuses with `"I could not find this in the provided documents."` when retrieval is empty or context lacks the answer.
- **Resilient LLM Fallback:** Calls Groq first (`tenacity` exponential-backoff retries plus a `max_tokens=1500` retry on empty/cut-off replies) and falls back automatically to Google Gemini.
- **FastAPI + Gradio UI:** Exposes `/health`, `/ingest`, `/query`, `/reset`, and `/docs`, with the Gradio Blocks UI mounted at `/`.
- **Public Demo Hardening:** In-memory per-IP rate limiting (10 requests/minute on `/query` and UI Ask), `X-Admin-Token` protection on `DELETE /reset`, hidden UI reset controls, 5 MB / 3-file upload caps, and a 3,000-chunk ceiling when `DEMO_MODE=true`.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Document Ingestion"]
        A["Upload / Load (.pdf, .txt, .md)"] --> B["Clean Text & Strip Headers"]
        B --> C["Chunk (800 chars, 150 overlap)"]
        C --> D["Embed (BGE-small)"]
        D --> E["ChromaDB + BM25 Index"]
    end

    subgraph Query["Question Answering"]
        Q["User Question"] --> R["Hybrid Retrieve (Vector + BM25 + RRF)"]
        R --> RR["Optional Cross-Encoder Rerank"]
        RR --> P["Build Grounded Prompt"]
        P --> L["LLM (Groq -> Gemini Fallback)"]
        L --> O["Cited Answer + Sources"]
    end
```

## Tech Stack

| Layer | Tool (Free & Open-Source) | Purpose |
| --- | --- | --- |
| API & Validation | FastAPI, Uvicorn, Pydantic v2, `pydantic-settings` | REST endpoints, schemas, env config |
| Web UI | Gradio | Interactive upload, chat, mode selector, sources |
| Vector & Keyword Search | ChromaDB, `rank_bm25` | Persistent cosine index + BM25Okapi |
| Embeddings & Reranking | `sentence-transformers` / `fastembed` (ONNX), CrossEncoder | Local PyTorch or slim production ONNX embeddings |
| Document Parsing | `pypdf` | PDF text extraction (page-level metadata) |
| LLM Providers | Groq SDK, `google-genai`, `tenacity` | Primary/fallback generation with retries |
| Quality & CI | `pytest`, `pytest-cov`, `ruff`, GitHub Actions | Offline unit tests, linting, formatting |
| Deployment | Docker (`python:3.11-slim`), Render | Containerized free web service |

## Evaluation

The evaluation harness (`eval/run_eval.py`) benchmarks retrieval and end-to-end answers on a 40-question hand-labeled set (`eval/questions.json`) built from `data/sample_docs/`:
- **12** questions on `company_handbook.md` (fictional Northwind Labs employee handbook)
- **11** questions on `nist_csf.pdf` (NIST Cybersecurity Framework 2.0)
- **11** questions on `nist_ai_rmf.pdf` (NIST AI Risk Management Framework 1.0)
- **6** unanswerable out-of-scope questions (`NOT_IN_DOCUMENTS`)

Metrics measured (with one uncounted warm-up query per mode before timing):
- **Retrieval (`34` answerable questions):** `Hit@1`, `Hit@3`, `Hit@5`, `MRR` (top 10), and average retrieval latency.
- **Full RAG (`40` questions, `hybrid` mode, `gemini / gemini-2.5-flash`):** strict 1–5 `LLM-judge` score (`temperature=0`), case-insensitive `Keyword Score`, `Citation Rate` over non-refused answers, `Refusal Accuracy` on unanswerable questions, `False Refusal Rate` on answerable questions, and end-to-end `p50` / `p95` pipeline latency.

### Retrieval Modes Comparison

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | 73.5% (25/34) | 91.2% (31/34) | 94.1% (32/34) | 0.831 | 42.8 |
| `bm25` | 82.3% (28/34) | 94.1% (32/34) | 94.1% (32/34) | 0.887 | 3.4 |
| `hybrid` | 82.3% (28/34) | 94.1% (32/34) | 94.1% (32/34) | 0.887 | 47.0 |
| `hybrid_rerank` | 91.2% (31/34) | 100.0% (34/34) | 100.0% (34/34) | 0.946 | 1415.1 |

### Hit@5 by Source File

| Mode | `company_handbook.md` | `nist_ai_rmf.pdf` | `nist_csf.pdf` |
| --- | ---: | ---: | ---: |
| `vector` | 100.0% (12/12) | 90.9% (10/11) | 90.9% (10/11) |
| `bm25` | 100.0% (12/12) | 81.8% (9/11) | 100.0% (11/11) |
| `hybrid` | 100.0% (12/12) | 90.9% (10/11) | 90.9% (10/11) |
| `hybrid_rerank` | 100.0% (12/12) | 100.0% (11/11) | 100.0% (11/11) |

### Full RAG Pipeline

| Mode | Judge Avg | Judge Errors | Keyword Score | Citation Rate | Refused | Refusal Acc | False Refusal | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid` | 4.59 (34/34) | 0 | 87.2% (34 ans) | 87.1% (27/31) | 9/40 | 100.0% (6/6) | 8.8% (3/34) | 1511.8 | 7349.2 |

### Findings

Adding the cross-encoder reranker (`hybrid_rerank`) yields the strongest retrieval gain—raising `Hit@1` from `82.3% (28/34)` to `91.2% (31/34)`, reaching `100.0% (34/34)` on both `Hit@3` and `Hit@5`, and improving `MRR` from `0.887` to `0.946`—at ~30.1x `hybrid` retrieval latency (`1415.1 ms` vs `47.0 ms`, and ~33.1x `vector`'s `42.8 ms`). On this 354-chunk corpus, `hybrid` ties `bm25` on overall `Hit@1` (`82.3%`), `Hit@3`/`Hit@5` (`94.1%`), and `MRR` (`0.887`) while running in `47.0 ms` vs `3.4 ms`, trading one hit between `nist_ai_rmf.pdf` (`90.9%` vs `81.8%`) and `nist_csf.pdf` (`90.9%` vs `100.0%`). End-to-end in `hybrid` mode (`gemini / gemini-2.5-flash`), the system achieved a `4.59 (34/34)` judge average (`0` judge errors), `87.2%` keyword score, `87.1% (27/31)` citation rate on non-refused answers, and `100.0% (6/6)` refusal accuracy alongside an `8.8% (3/34)` false refusal rate (`p50 = 1511.8 ms`, `p95 = 7349.2 ms`).

## Design Decisions & Trade-Offs

- **Chunk Size 800 / Overlap 150:** Keeps complete policy clauses and NIST subcategories intact inside a single chunk while preserving boundary context across splits.
- **Hybrid Retrieval with RRF:** Combines dense semantic search (`BAAI/bge-small-en-v1.5`) with exact identifier/keyword matching (e.g., `PR.DS-11`, `GV.OC`) without needing fragile score normalization.
- **Reranker Disabled on Render (`RERANKER_ENABLED=false`) vs. Evaluated Locally:** While `hybrid_rerank` hits `100.0%` Hit@5 locally, PyTorch + CrossEncoder weights exceed Render's 512 MB free RAM ceiling. Production turns off the reranker and omits `hybrid_rerank` from the UI/API mode list, falling back to `hybrid` RRF.
- **`fastembed` (ONNX) in Production:** Swapping `sentence-transformers` + `torch` for `fastembed` quantized ONNX embeddings and pre-building the Chroma index at Docker build time (`scripts/build_index.py`) keeps measured peak runtime resident memory (`scripts/check_memory.py`) at **346.6 MB**—comfortably inside Render's 512 MB limit.

## Limitations

- **Small Benchmark:** Only `34` answerable questions (each question shifts accuracy by ~`2.9` percentage points) plus `6` unanswerable questions.
- **Same-Family LLM Judge:** In the full run above, both generation and judging ran on `gemini-2.5-flash`, which can introduce self-evaluation bias.
- **Imperfect Citations & False Refusals:** `87.1% (27/31)` of non-refused answers used valid `[n]` brackets (models occasionally emit non-ASCII brackets or omit citations), and `8.8% (3/34)` of answerable questions were falsely refused.
- **Free-Tier Ephemerality:** Render's free container sleeps after 15 minutes of inactivity and resets container-local uploads on restart or redeploy.
- **No User Authentication:** Only `DELETE /reset` is protected (via `X-Admin-Token` in `DEMO_MODE`); there are no user accounts or per-user document isolation.
- **English Only:** Configured around `BAAI/bge-small-en-v1.5` and English prompts.

## Quick Start (Local)

```powershell
# 1. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements-dev.txt

# 3. Configure environment variables
copy .env.example .env
# Edit .env and add your GROQ_API_KEY and/or GEMINI_API_KEY

# 4. Run tests and linter
ruff check .
pytest

# 5. Start the FastAPI + Gradio app (auto-ingests data/sample_docs if empty)
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` for the Gradio UI or `http://127.0.0.1:8000/docs` for Swagger API docs.

## API Reference

```bash
# Health check
curl http://127.0.0.1:8000/health

# Upload and index a document (.pdf, .txt, .md)
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@data/sample_docs/company_handbook.md"

# Ask a question
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do employees receive?", "top_k": 5, "mode": "hybrid"}'
```

## Deployment (Render Free Tier)

This repository includes [render.yaml](render.yaml) and [Dockerfile](Dockerfile) for one-click deployment on Render's free Docker web service tier (512 MB RAM, no GPU).

### Environment Variables
Set these secret values in the Render dashboard (`sync: false`):
- `GROQ_API_KEY`: Primary LLM API key.
- `GEMINI_API_KEY`: Fallback LLM API key.
- `ADMIN_TOKEN`: Token required in the `X-Admin-Token` header for `DELETE /reset` when `DEMO_MODE=true`.

Pre-configured deployment defaults:
- `EMBEDDING_BACKEND=fastembed`: Lightweight ONNX embeddings (`BAAI/bge-small-en-v1.5`) without `torch` or `sentence-transformers`.
- `RERANKER_ENABLED=false`: Disables the cross-encoder reranker and omits `hybrid_rerank` from the UI and OpenAPI mode lists.
- `DEMO_MODE=true`: Hides the Reset controls in the UI, enforces a 5 MB / 3-file upload limit, caps total chunks at 3,000, and rate-limits queries to 10 requests/minute per IP.

### Free-Tier Behavior
- **Sleep & Wake-Up:** Render's free tier spins down after **15 minutes** of inactivity; the first request after sleep takes roughly **30 to 60 seconds** to wake up. The sample index and FastEmbed model weights are baked into the image at build time (`scripts/build_index.py`) so startup does not re-download or re-embed `data/sample_docs/`.

## Future Work

- Evaluate full RAG across `hybrid_rerank` locally and judge with an independent cross-family model.
- Persist uploaded documents and vector indices in external storage (e.g., managed Qdrant/pgvector + object storage).
- Add streaming responses, multi-user authentication, and multilingual embedding support.

## License

MIT License.
