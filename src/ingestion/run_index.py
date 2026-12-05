import inspect
from dotenv import load_dotenv

from src.config import settings
from src.ingestion.embedder import GeminiEmbedder
from src.storage.catalog import CatalogStore
from src.storage.vector_store import VectorChunkInput, VectorStore


def _format_chunk_for_embedding(
    file_name: str,
    section_header: str,
    raw_text: str,
) -> str:
    return f"[{file_name} | {section_header}] {raw_text}".strip()


def _build_embedder(embedding_model: str, vector_size: int) -> GeminiEmbedder:
    sig = inspect.signature(GeminiEmbedder.__init__)
    params = sig.parameters
    kwargs = {}
    if "model" in params:
        kwargs["model"] = embedding_model
    if "output_dimensionality" in params:
        kwargs["output_dimensionality"] = vector_size
    elif "dimensions" in params:
        kwargs["dimensions"] = vector_size
    return GeminiEmbedder(**kwargs)


def _make_vector_chunk_input(
    *,
    chunk_id: str,
    doc_id: str,
    file_name: str,
    chunk_index: int,
    section_header: str,
    raw_text: str,
    token_estimate: int,
    vector: list[float],
) -> VectorChunkInput:
    sig = inspect.signature(VectorChunkInput)
    payload = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "file_name": file_name,
        "chunk_index": chunk_index,
        "section_header": section_header,
        "raw_text": raw_text,
        "token_estimate": token_estimate,
    }

    kwargs = {}
    for name, param in sig.parameters.items():
        if name in ("id", "chunk_id"):
            kwargs[name] = chunk_id
        elif name in ("vector", "embedding", "values"):
            kwargs[name] = vector
        elif name in ("payload", "metadata"):
            kwargs[name] = payload
        elif name in payload:
            kwargs[name] = payload[name]
        elif param.default is inspect.Parameter.empty:
            kwargs[name] = None

    return VectorChunkInput(**kwargs)


def index_chunked_documents(batch_size: int = 32) -> None:
    load_dotenv()

    collection_name = getattr(settings, "qdrant_collection", "delta_rag_chunks")
    vector_size = getattr(settings, "embedding_dimensions", 768)
    embedding_model = getattr(settings, "embedding_model", "gemini-embedding-001")

    catalog = CatalogStore(settings.duckdb_path)
    vector_store = VectorStore(
        path=settings.qdrant_path,
        collection_name=collection_name,
        vector_size=vector_size,
    )
    embedder = _build_embedder(embedding_model=embedding_model, vector_size=vector_size)

    try:
        chunked_docs = catalog.get_documents_by_status("chunked")
        print(f"Documents to index: {len(chunked_docs)}")

        for doc_id, _rel_file_path, file_name in chunked_docs:
            rows = catalog.conn.execute(
                """
                SELECT chunk_id, chunk_index, section_header, raw_text, token_estimate
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC
                """,
                [doc_id],
            ).fetchall()

            if not rows:
                catalog.update_document_status(doc_id, status="indexed")
                print(f"  [OK] {file_name} -> 0 chunks (marked indexed)")
                continue

            texts_to_embed = [
                _format_chunk_for_embedding(file_name, section_header or "", raw_text or "")
                for _chunk_id, _chunk_index, section_header, raw_text, _token_est in rows
            ]

            vectors: list[list[float]] = []
            for start in range(0, len(texts_to_embed), batch_size):
                batch_texts = texts_to_embed[start : start + batch_size]
                vectors.extend(embedder.embed_documents(batch_texts))

            items: list[VectorChunkInput] = []
            for (chunk_id, chunk_index, section_header, raw_text, token_est), vec in zip(
                rows, vectors
            ):
                items.append(
                    _make_vector_chunk_input(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        file_name=file_name,
                        chunk_index=chunk_index,
                        section_header=section_header or "",
                        raw_text=raw_text or "",
                        token_estimate=token_est or 0,
                        vector=vec,
                    )
                )

            vector_store.upsert_chunks(items=items, batch_size=100)
            catalog.update_document_status(doc_id, status="indexed")
            print(f"  [OK] {file_name} -> indexed {len(items)} chunks")

        print("Document status summary:", catalog.summary_counts())
    finally:
        catalog.close()


if __name__ == "__main__":
    index_chunked_documents()