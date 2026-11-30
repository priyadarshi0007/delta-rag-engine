from typing import Sequence

import duckdb
from qdrant_client.models import Distance

from src.config import settings
from src.ingestion.embedder import GeminiEmbedder
from src.retrieval.types import RetrievedChunk
from src.storage.vector_store import VectorStore


class VectorRetriever:
    """Semantic retriever backed by Gemini embeddings, Qdrant, and DuckDB hydration."""

    def __init__(
        self,
        embedder: GeminiEmbedder | None = None,
        vector_store: VectorStore | None = None,
        duckdb_path: str | None = None,
        collection_name: str = "delta_rag_chunks",
        vector_size: int = 768,
        qdrant_path: str = "storage/qdrant",
    ) -> None:
        self.embedder = embedder or GeminiEmbedder(output_dimensionality=vector_size)
        self.vector_store = vector_store or VectorStore(
            collection_name=collection_name,
            vector_size=vector_size,
            path=qdrant_path,
            distance=Distance.COSINE,
        )
        self.duckdb_path = str(duckdb_path or settings.duckdb_path)

    def _hydrate_from_duckdb(self, chunk_ids: Sequence[str]) -> dict[str, dict]:
        """Fetches raw_text and canonical chunk fields from DuckDB in read-only mode."""
        if not chunk_ids:
            return {}

        placeholders = ", ".join(["?"] * len(chunk_ids))
        query = f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                d.file_name,
                c.section_header,
                c.chunk_index,
                c.raw_text
            FROM chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            WHERE c.chunk_id IN ({placeholders})
        """

        con = duckdb.connect(self.duckdb_path, read_only=True)
        try:
            rows = con.execute(query, list(chunk_ids)).fetchall()
        finally:
            con.close()

        hydrated: dict[str, dict] = {}
        for chunk_id, doc_id, file_name, section_header, chunk_index, raw_text in rows:
            hydrated[chunk_id] = {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "file_name": file_name,
                "section_header": section_header,
                "chunk_index": chunk_index,
                "raw_text": raw_text,
            }
        return hydrated

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievedChunk]:
        """Embeds query, searches Qdrant, and returns hydrated RetrievedChunk objects."""
        query_vector = self.embedder.embed_query(query)
        hits = self.vector_store.search(query_vector, limit=limit)
        if not hits:
            return []

        chunk_ids = [h["chunk_id"] for h in hits]
        hydrated_map = self._hydrate_from_duckdb(chunk_ids)

        results: list[RetrievedChunk] = []
        for hit in hits:
            cid = hit["chunk_id"]
            meta = hydrated_map.get(cid)
            if not meta:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=meta["doc_id"],
                    file_name=meta["file_name"],
                    section_header=meta["section_header"],
                    chunk_index=meta["chunk_index"],
                    raw_text=meta["raw_text"],
                    score=float(hit["score"]),
                    sources=["vector"],
                )
            )
        return results