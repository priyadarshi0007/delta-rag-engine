from dataclasses import dataclass
from typing import Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


@dataclass(frozen=True)
class VectorChunkInput:
    chunk_id: str
    doc_id: str
    file_name: str
    section_header: str
    chunk_index: int
    vector: list[float]


class VectorStore:
    """Manages Qdrant collection setup, idempotent upserts, and vector search."""

    def __init__(
        self,
        collection_name: str,
        vector_size: int,
        path: str | None = None,
        url: str | None = None,
        distance: Distance = Distance.COSINE,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size

        if url:
            self.client = QdrantClient(url=url)
        elif path:
            self.client = QdrantClient(path=path)
        else:
            raise ValueError("Provide either 'path' (local Qdrant) or 'url' (Qdrant server).")

        self._ensure_collection(distance=distance)

    def _ensure_collection(self, distance: Distance) -> None:
        """Creates the collection if it does not already exist."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=distance,
                ),
            )

    @staticmethod
    def chunk_id_to_point_id(chunk_id: str) -> str:
        """Maps a string chunk_id deterministically to a UUID for Qdrant."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def upsert_chunks(self, items: list[VectorChunkInput], batch_size: int = 100) -> int:
        """Upserts chunk vectors and lightweight metadata in batches; returns count upserted."""
        if not items:
            return 0

        total_upserted = 0
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            points = [
                PointStruct(
                    id=self.chunk_id_to_point_id(item.chunk_id),
                    vector=item.vector,
                    payload={
                        "chunk_id": item.chunk_id,
                        "doc_id": item.doc_id,
                        "file_name": item.file_name,
                        "section_header": item.section_header,
                        "chunk_index": item.chunk_index,
                    },
                )
                for item in batch
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            total_upserted += len(points)

        return total_upserted

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Removes all vectors belonging to a document (useful when a file changes or is removed)."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Runs nearest-neighbor search and returns payload + similarity score."""
        query_filter = None
        if doc_id:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            query_filter = Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "score": point.score,
                    "chunk_id": payload.get("chunk_id"),
                    "doc_id": payload.get("doc_id"),
                    "file_name": payload.get("file_name"),
                    "section_header": payload.get("section_header"),
                    "chunk_index": payload.get("chunk_index"),
                }
            )
        return results

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name, exact=True).count