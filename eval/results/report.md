# Evaluation Report

## Configuration
- **Date (UTC):** 2026-12-02 11:27 UTC
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Chunk Size / Overlap:** 800 / 150
- **Questions:** 40 (34 answerable, 6 unanswerable)
- **LLM Provider / Model:** gemini / gemini-2.5-flash
- **Timing Note:** One uncounted warm-up query was run per mode before timing to exclude model-loading overhead.

## Retrieval Modes Comparison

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

## Full RAG Pipeline

| Mode | Judge Avg | Judge Errors | Keyword Score | Citation Rate | Refused | Refusal Acc | False Refusal | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid` | 4.59 (34/34) | 0 | 87.2% (34 ans) | 87.1% (27/31) | 9/40 | 100.0% (6/6) | 8.8% (3/34) | 1511.8 | 7349.2 |
