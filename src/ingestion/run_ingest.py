from src.config import settings
from src.ingestion.chunker import chunk_blocks
from src.ingestion.parser import parse_document
from src.ingestion.scanner import run_scan
from src.storage.catalog import CatalogStore


def ingest_all() -> None:
    scan_stats = run_scan()
    print(f"Scan stats: {scan_stats}")

    catalog = CatalogStore(settings.duckdb_path)
    try:
        pending_docs = catalog.get_documents_by_status("discovered")
        print(f"Documents to chunk: {len(pending_docs)}")

        for doc_id, rel_file_path, file_name in pending_docs:
            full_path = settings.project_root / rel_file_path
            try:
                catalog.delete_chunks_for_doc(doc_id)
                blocks = parse_document(full_path)
                chunk_records = list(
                    chunk_blocks(
                        doc_id=doc_id,
                        blocks=blocks,
                        chunk_size_tokens=settings.chunk_size_tokens,
                        overlap_tokens=settings.chunk_overlap_tokens,
                    )
                )
                rows = [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.chunk_index,
                        c.section_header,
                        c.raw_text,
                        c.token_estimate,
                    )
                    for c in chunk_records
                ]
                catalog.save_chunks(rows)
                catalog.update_document_status(doc_id, status="chunked")
                print(f"  [OK] {file_name} -> {len(rows)} chunks")
            except Exception as exc:
                catalog.update_document_status(doc_id, status="failed", error_message=str(exc))
                print(f"  [ERR] {file_name}: {exc}")

        print("Document status summary:", catalog.summary_counts())
        total_chunks = catalog.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(f"Total chunks in catalog.duckdb: {total_chunks}")
    finally:
        catalog.close()


if __name__ == "__main__":
    ingest_all()