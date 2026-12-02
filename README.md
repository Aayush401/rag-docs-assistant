# rag-docs-assistant

![CI](https://github.com/Aayush401/rag-docs-assistant/actions/workflows/ci.yml/badge.svg)

Work in progress.

## Live Demo

Try the live Gradio & FastAPI demo (ask questions over the sample handbook and NIST PDFs or upload your own docs): https://rag-docs-assistant-7sv0.onrender.com/

> Note: This free Render instance sleeps when idle, so the first page load can take up to a minute to wake up.

## Deployment (Render Free Tier)

This project can be deployed on Render's free Docker web service tier (512 MB RAM, no GPU) using [render.yaml](render.yaml) and [Dockerfile](Dockerfile).

### Environment Variables
Set these in the Render dashboard (`sync: false` secrets):
- `GROQ_API_KEY`: Primary LLM API key.
- `GEMINI_API_KEY`: Fallback LLM API key.
- `ADMIN_TOKEN`: Secret header token (`X-Admin-Token`) required for `DELETE /reset` when `DEMO_MODE=true`.

Pre-configured deployment defaults:
- `EMBEDDING_BACKEND=fastembed`: Lightweight ONNX embeddings (`BAAI/bge-small-en-v1.5`) without `torch` or `sentence-transformers`.
- `RERANKER_ENABLED=false`: Disables the cross-encoder reranker and omits `hybrid_rerank` from the UI/API mode list.
- `DEMO_MODE=true`: Hides the Reset button in the UI, enforces a 5 MB / 3-file upload limit, caps the index at 3,000 chunks, and rate-limits queries to 10 requests/minute per IP.

### Free-Tier Behavior & Trade-Offs
- **Sleep & Wake-Up:** Render's free tier spins down after **15 minutes** of inactivity; the first request after sleep takes roughly **30 to 60 seconds** to wake up. The sample index and FastEmbed model weights are baked into the Docker image at build time (`scripts/build_index.py`) so startup does not re-download or re-embed documents.
- **Why the Cross-Encoder Reranker Is Disabled in Production:** Loading PyTorch (`torch`) and the cross-encoder alongside ChromaDB and Gradio pushes memory past Render's **512 MB RAM** limit. Switching to `fastembed` (ONNX) and `RERANKER_ENABLED=false` uses RRF `hybrid` retrieval instead, keeping memory well within the free-tier ceiling.
