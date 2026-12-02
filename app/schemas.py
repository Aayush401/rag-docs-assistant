"""Pydantic request and response schemas for the RAG API."""

from typing import Literal

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    """Response returned after ingesting a document."""

    filename: str
    chunks_added: int
    total_chunks: int


class QueryRequest(BaseModel):
    """Request payload for querying indexed documents."""

    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = "hybrid"


class Source(BaseModel):
    """A retrieved document chunk cited in a query answer."""

    file: str
    page: int
    snippet: str
    score: float


class QueryResponse(BaseModel):
    """Response payload containing the generated answer and its sources."""

    answer: str
    sources: list[Source]
    latency_ms: float
    provider: str = ""
    model: str = ""


class HealthResponse(BaseModel):
    """Health check response reporting service status and index size."""

    status: str
    chunks_indexed: int
