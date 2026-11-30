from datetime import datetime, timezone
from pathlib import Path
import duckdb


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id VARCHAR PRIMARY KEY,
    file_path VARCHAR NOT NULL,
    file_name VARCHAR NOT NULL,
    sha256_hash VARCHAR NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    status VARCHAR NOT NULL,          -- 'discovered', 'chunked', 'indexed', 'failed'
    error_message VARCHAR,
    discovered_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id VARCHAR PRIMARY KEY,
    doc_id VARCHAR NOT NULL,
    chunk_index INTEGER NOT NULL,
    section_header VARCHAR,
    raw_text VARCHAR NOT NULL,
    token_estimate INTEGER NOT NULL,
    created_at TIMESTAMP NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);
"""


class CatalogStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(SCHEMA_SQL)

    def get_existing_hashes(self) -> dict[str, tuple[str, str]]:
        """Returns {doc_id: (sha256_hash, status)} for fast delta checks."""
        rows = self.conn.execute("SELECT doc_id, sha256_hash, status FROM documents").fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def upsert_document(
        self,
        doc_id: str,
        file_path: str,
        file_name: str,
        sha256_hash: str,
        file_size_bytes: int,
        status: str = "discovered",
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        self.conn.execute(
            """
            INSERT INTO documents (
                doc_id, file_path, file_name, sha256_hash, file_size_bytes,
                status, error_message, discovered_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (doc_id) DO UPDATE SET
                file_path = excluded.file_path,
                file_name = excluded.file_name,
                sha256_hash = excluded.sha256_hash,
                file_size_bytes = excluded.file_size_bytes,
                status = excluded.status,
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            [
                doc_id,
                file_path,
                file_name,
                sha256_hash,
                file_size_bytes,
                status,
                error_message,
                now,
                now,
            ],
        )

    def delete_chunks_for_doc(self, doc_id: str) -> None:
        """Removes stale chunks before re-chunking a modified document."""
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])

    def summary_counts(self) -> list[tuple[str, int]]:
        return self.conn.execute(
            "SELECT status, COUNT(*) FROM documents GROUP BY status ORDER BY status"
        ).fetchall()

    def close(self) -> None:
        self.conn.close()
        
    def save_chunks(self, chunks: list[tuple[str, str, int, str, str, int]]) -> None:
        """Inserts chunk rows: (chunk_id, doc_id, chunk_index, section_header, raw_text, token_estimate)."""
        if not chunks:
            return
        now = datetime.now(timezone.utc)
        rows = [(*c, now) for c in chunks]
        self.conn.executemany(
            """
            INSERT INTO chunks (
                chunk_id, doc_id, chunk_index, section_header, raw_text, token_estimate, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def update_document_status(
        self, doc_id: str, status: str, error_message: str | None = None
    ) -> None:
        now = datetime.now(timezone.utc)
        self.conn.execute(
            """
            UPDATE documents
            SET status = ?, error_message = ?, updated_at = ?
            WHERE doc_id = ?
            """,
            [status, error_message, now, doc_id],
        )

    def get_documents_by_status(self, status: str) -> list[tuple[str, str, str]]:
        """Returns (doc_id, file_path, file_name) for matching documents."""
        return self.conn.execute(
            "SELECT doc_id, file_path, file_name FROM documents WHERE status = ?",
            [status],
        ).fetchall()