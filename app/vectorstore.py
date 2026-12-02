"""Persistent Chroma vector store paired with an in-memory BM25 keyword index."""

import hashlib
import re
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.embeddings import get_embedder

_TOKEN_RE = re.compile(r"\w+")
_UPSERT_BATCH_SIZE = 500


def _tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric word tokens."""
    return _TOKEN_RE.findall(text.lower())


class VectorStore:
    """Hybrid-ready document store backed by ChromaDB and rank_bm25."""

    def __init__(
        self,
        persist_dir: str | None = None,
        embedder: Any | None = None,
    ) -> None:
        """Connect to ChromaDB and rebuild BM25 if chunks already exist."""
        self.persist_dir: str = persist_dir or get_settings().CHROMA_DIR
        self.embedder: Any = embedder if embedder is not None else get_embedder()
        self._collection_name: str = "documents"
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection: Collection = self._get_or_create_collection()
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[dict[str, Any]] = []

        if self.count() > 0:
            self._rebuild_bm25()

    def _get_or_create_collection(self) -> Collection:
        """Get or create the cosine-similarity documents collection."""
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def make_chunk_id(chunk: dict[str, Any]) -> str:
        """Compute a deterministic SHA-1 ID from file, page, and text."""
        raw = f"{chunk['file']}::{chunk['page']}::{chunk['text']}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _rebuild_bm25(self) -> None:
        """Rebuild the BM25 index from all chunks currently stored in Chroma."""
        chunks = self.get_all_chunks()
        if not chunks:
            self._bm25 = None
            self._bm25_chunks = []
            return

        tokenized_corpus = [_tokenize(chunk["text"]) for chunk in chunks]
        if not any(tokenized_corpus):
            self._bm25 = None
            self._bm25_chunks = []
            return

        self._bm25_chunks = chunks
        self._bm25 = BM25Okapi(tokenized_corpus)

    def add_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """Embed and upsert only unseen chunks, returning the count of new chunks added."""
        if not chunks:
            return 0

        deduped_by_id: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            doc_id = self.make_chunk_id(chunk)
            if doc_id not in deduped_by_id:
                deduped_by_id[doc_id] = chunk

        candidate_ids = list(deduped_by_id.keys())
        existing_ids: set[str] = set()
        for start in range(0, len(candidate_ids), _UPSERT_BATCH_SIZE):
            batch_ids = candidate_ids[start : start + _UPSERT_BATCH_SIZE]
            existing = self._collection.get(ids=batch_ids, include=[])
            existing_ids.update(existing.get("ids", []))

        new_items = [
            (doc_id, chunk) for doc_id, chunk in deduped_by_id.items() if doc_id not in existing_ids
        ]
        if not new_items:
            return 0

        texts = [chunk["text"] for _, chunk in new_items]
        embeddings = self.embedder.embed_documents(texts)

        for start in range(0, len(new_items), _UPSERT_BATCH_SIZE):
            batch_items = new_items[start : start + _UPSERT_BATCH_SIZE]
            batch_embeddings = embeddings[start : start + _UPSERT_BATCH_SIZE]
            self._collection.upsert(
                ids=[doc_id for doc_id, _ in batch_items],
                embeddings=batch_embeddings,
                documents=[chunk["text"] for _, chunk in batch_items],
                metadatas=[
                    {
                        "file": str(chunk["file"]),
                        "page": int(chunk["page"]),
                        "chunk_id": str(chunk.get("chunk_id") or doc_id),
                    }
                    for doc_id, chunk in batch_items
                ],
            )

        self._rebuild_bm25()
        return len(new_items)

    def vector_search(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return up to k chunks ranked by cosine similarity (higher is better)."""
        total = self.count()
        if k <= 0 or total == 0 or not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)
        if not query_embedding:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for doc_id, text, meta, distance in zip(ids, documents, metadatas, distances, strict=True):
            meta_dict = meta or {}
            hits.append(
                {
                    "text": text,
                    "file": meta_dict.get("file", ""),
                    "page": int(meta_dict.get("page", 1)),
                    "chunk_id": meta_dict.get("chunk_id", doc_id),
                    "score": float(1.0 - distance),
                }
            )
        return hits

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return every stored chunk with its file, page, and chunk_id metadata."""
        if self.count() == 0:
            return []

        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        chunks: list[dict[str, Any]] = []
        for doc_id, text, meta in zip(ids, documents, metadatas, strict=True):
            meta_dict = meta or {}
            chunks.append(
                {
                    "text": text,
                    "file": meta_dict.get("file", ""),
                    "page": int(meta_dict.get("page", 1)),
                    "chunk_id": meta_dict.get("chunk_id", doc_id),
                }
            )
        return chunks

    def count(self) -> int:
        """Return the number of chunks stored in the Chroma collection."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete all stored vectors and recreate an empty collection."""
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._get_or_create_collection()
        self._bm25 = None
        self._bm25_chunks = []

    def bm25_search(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return up to k chunks ranked by BM25 keyword score."""
        if k <= 0 or self._bm25 is None or not self._bm25_chunks:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(self._bm25_chunks)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[:k]

        return [
            {
                **self._bm25_chunks[idx],
                "score": float(scores[idx]),
            }
            for idx in ranked_indices
        ]


@lru_cache
def get_vector_store() -> VectorStore:
    """Return one shared cached VectorStore instance."""
    return VectorStore()
