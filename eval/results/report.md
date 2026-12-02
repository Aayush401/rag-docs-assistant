# Evaluation Report

## Configuration
- **Date (UTC):** 2026-12-02 10:31 UTC
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Chunk Size / Overlap:** 800 / 150
- **Questions:** 40 (34 answerable, 6 unanswerable)
- **LLM Provider / Model:** groq / openai/gpt-oss-120b

## Retrieval Modes Comparison

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vector` | 0.735 | 0.912 | 0.941 | 0.831 | 491.6 |
| `bm25` | 0.824 | 0.941 | 0.941 | 0.887 | 3.1 |
| `hybrid` | 0.824 | 0.941 | 0.941 | 0.887 | 47.6 |
| `hybrid_rerank` | 0.912 | 1.000 | 1.000 | 0.946 | 1450.8 |

### Hit@5 by Source File

| Mode | `company_handbook.md` | `nist_ai_rmf.pdf` | `nist_csf.pdf` |
| --- | ---: | ---: | ---: |
| `vector` | 1.000 | 0.909 | 0.909 |
| `bm25` | 1.000 | 0.818 | 1.000 |
| `hybrid` | 1.000 | 0.909 | 0.909 |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 |

## Full RAG Pipeline

| Mode | Judge Avg | Keyword Score | Citation Rate | Refusal Acc | False Refusal | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid` | 4.76 | 0.762 | 0.294 | 1.000 | 0.059 | 2094.1 | 9214.4 |
| `hybrid_rerank` | 4.91 | 0.804 | 0.265 | 1.000 | 0.000 | 3179.1 | 13850.0 |
