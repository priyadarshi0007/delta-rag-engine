from collections import defaultdict
from dotenv import load_dotenv
from qdrant_client.models import Distance

from src.config import settings
from src.ingestion.embedder import GeminiEmbedder
from src.storage.catalog import CatalogStore
from src.storage.vector_store import VectorChunkInput, VectorStore

COLLECTION_NAME = "delta_rag_chunks"
VECTOR_DIM = 768
EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 100


def _format_for_embedding(file_name: str, section_header: str, raw_text: str) -> str:
    """Enriches chunk text with file and section context for stronger semantic retrieval."""
    return f"File: {file_name} | Section: {section_header} | {raw_text}"


def index_chunked_documents(
    collection_name: str = COLLECTION_NAME,
    vector_dim: int = VECTOR_DIM,
    qdrant_path: str = "storage/qdrant",
) -> None:
    load_dotenv()

    catalog = CatalogStore(settings.duckdb_path)
    embedder = GeminiEmbedder(
        model="gemini-embedding-001",
        output_dimensionality=vector_dim,
        batch_size=EMBED_BATCH_SIZE,
    )
    vector_store = VectorStore(
        collection_name=collection_name,
        vector_size=vector_dim,
        path=qdrant_path,
        distance=Distance.COSINE,
    )

    try:
        rows = catalog.conn.execute(
            """
            SELECT
                c.chunk_id,
                c.doc_id,
                d.file_name,
                c.section_header,
                c.chunk_index,
                c.raw_text
            FROM chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            WHERE d.status = 'chunked'
            ORDER BY d.file_name, c.chunk_index
            """
        ).fetchall()

        if not rows:
            print("No chunks with document status 'chunked' to index.")
            print("Document status summary:", catalog.summary_counts())
            return

        print(f"Found {len(rows)} chunks across 'chunked' documents to embed and index.")

        enriched_texts = [
            _format_for_embedding(file_name=r[2], section_header=r[3], raw_text=r[5])
            for r in rows
        ]
        vectors = embedder.embed_documents(enriched_texts)

        if len(vectors) != len(rows):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(vectors)} vectors for {len(rows)} chunks."
            )

        vector_inputs: list[VectorChunkInput] = []
        chunks_by_doc: dict[str, int] = defaultdict(int)
        doc_names: dict[str, str] = {}

        for row, vec in zip(rows, vectors):
            chunk_id, doc_id, file_name, section_header, chunk_index, _raw_text = row
            vector_inputs.append(
                VectorChunkInput(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    file_name=file_name,
                    section_header=section_header,
                    chunk_index=chunk_index,
                    vector=vec,
                )
            )
            chunks_by_doc[doc_id] += 1
            doc_names[doc_id] = file_name

        upserted = vector_store.upsert_chunks(vector_inputs, batch_size=UPSERT_BATCH_SIZE)
        print(f"Upserted {upserted} vectors into Qdrant collection '{collection_name}'.")

        for doc_id, count in chunks_by_doc.items():
            catalog.update_document_status(doc_id, status="indexed")
            print(f"  [INDEXED] {doc_names[doc_id]} ({count} chunks)")

        print("Document status summary:", catalog.summary_counts())
        print(f"Total points in Qdrant '{collection_name}': {vector_store.count()}")
    finally:
        catalog.close()


if __name__ == "__main__":
    index_chunked_documents()