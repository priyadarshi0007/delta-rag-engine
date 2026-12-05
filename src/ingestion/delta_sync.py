from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Callable, Iterable
import uuid

import duckdb
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.ingestion.docx_parser import ParsedChunk, parse_docx_transcript


@dataclass
class DeltaPlan:
    deleted_doc_ids: list[str]
    unchanged_doc_ids: list[str]
    changed_or_new_paths: list[Path]


def sha256_file(path: Path, block_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _get_table_columns(conn: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    return {row[1] for row in rows}


def ensure_delta_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            doc_id VARCHAR PRIMARY KEY,
            file_path VARCHAR NOT NULL,
            sha256_hash VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            discovered_at TIMESTAMP NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id VARCHAR PRIMARY KEY,
            doc_id VARCHAR NOT NULL,
            file_name VARCHAR NOT NULL,
            doc_type VARCHAR NOT NULL,
            section_type VARCHAR NOT NULL,
            section_header VARCHAR,
            chunk_index INTEGER NOT NULL,
            chunk_hash VARCHAR NOT NULL,
            raw_text VARCHAR NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sync_runs (
            run_id VARCHAR PRIMARY KEY,
            run_at TIMESTAMP NOT NULL,
            data_dir VARCHAR NOT NULL,
            collection_name VARCHAR NOT NULL,
            deleted_docs INTEGER NOT NULL,
            unchanged_docs INTEGER NOT NULL,
            changed_or_new_docs INTEGER NOT NULL,
            upserted_chunks INTEGER NOT NULL
        );
        """
    )


def plan_delta(
    conn: duckdb.DuckDBPyConnection,
    data_dir: Path,
    supported_extensions: set[str] = {".docx", ".pdf"},
) -> tuple[DeltaPlan, dict[str, tuple[str, Path]]]:
    """Compare current files in data_dir against DuckDB documents table."""
    doc_cols = _get_table_columns(conn, "documents")
    hash_col = "sha256_hash" if "sha256_hash" in doc_cols else "doc_hash"

    existing_rows = conn.execute(
        f"SELECT doc_id, {hash_col} FROM documents"
    ).fetchall()
    existing_hashes: dict[str, str] = {
        row[0]: row[1] for row in existing_rows if row[1] is not None
    }

    current_docs: dict[str, tuple[str, Path]] = {}
    if data_dir.exists():
        for path in sorted(data_dir.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in supported_extensions or path.name.startswith("~$"):
                continue
            doc_id = path.stem
            current_docs[doc_id] = (sha256_file(path), path)

    deleted_doc_ids = sorted(set(existing_hashes.keys()) - set(current_docs.keys()))
    unchanged_doc_ids: list[str] = []
    changed_or_new_paths: list[Path] = []

    for doc_id, (doc_hash, path) in current_docs.items():
        if existing_hashes.get(doc_id) == doc_hash:
            unchanged_doc_ids.append(doc_id)
        else:
            changed_or_new_paths.append(path)

    return (
        DeltaPlan(
            deleted_doc_ids=deleted_doc_ids,
            unchanged_doc_ids=unchanged_doc_ids,
            changed_or_new_paths=changed_or_new_paths,
        ),
        current_docs,
    )


def delete_docs_from_qdrant(
    client: QdrantClient,
    collection_name: str,
    doc_ids: Iterable[str],
) -> None:
    if not client.collection_exists(collection_name):
        return
    for doc_id in doc_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="doc_id",
                            match=qmodels.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )


def _upsert_document_record(
    conn: duckdb.DuckDBPyConnection,
    doc_cols: set[str],
    *,
    doc_id: str,
    file_name: str,
    file_path: Path,
    doc_type: str,
    doc_hash: str,
    status: str = "indexed",
) -> None:
    now_ts = datetime.now(timezone.utc)
    if "sha256_hash" in doc_cols:
        conn.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])
        conn.execute(
            """
            INSERT INTO documents (doc_id, file_path, sha256_hash, status, discovered_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            [doc_id, str(file_path), doc_hash, status, now_ts],
        )
    else:
        conn.execute(
            """
            INSERT OR REPLACE INTO documents (doc_id, file_name, doc_type, doc_hash)
            VALUES (?, ?, ?, ?)
            """,
            [doc_id, file_name, doc_type, doc_hash],
        )


def _record_sync_run(
    conn: duckdb.DuckDBPyConnection,
    *,
    data_dir: Path,
    collection_name: str,
    deleted_docs: int,
    unchanged_docs: int,
    changed_or_new_docs: int,
    upserted_chunks: int,
) -> None:
    conn.execute(
        """
        INSERT INTO sync_runs (
            run_id, run_at, data_dir, collection_name,
            deleted_docs, unchanged_docs, changed_or_new_docs, upserted_chunks
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            str(uuid.uuid4()),
            datetime.now(timezone.utc),
            str(data_dir),
            collection_name,
            deleted_docs,
            unchanged_docs,
            changed_or_new_docs,
            upserted_chunks,
        ],
    )


def run_incremental_sync(
    *,
    data_dir: str | Path,
    duckdb_path: str | Path,
    qdrant_client: QdrantClient,
    collection_name: str,
    pdf_parser: Callable[[Path], list[ParsedChunk]],
    embed_and_upsert: Callable[[list[ParsedChunk]], None],
) -> dict[str, int]:
    data_path = Path(data_dir)
    conn = duckdb.connect(str(duckdb_path))
    try:
        ensure_delta_tables(conn)
        doc_cols = _get_table_columns(conn, "documents")
        plan, current_docs = plan_delta(conn, data_path)

        # 1. Remove deleted docs from Qdrant & DuckDB
        if plan.deleted_doc_ids:
            delete_docs_from_qdrant(qdrant_client, collection_name, plan.deleted_doc_ids)
            for doc_id in plan.deleted_doc_ids:
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
                conn.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])

        # 2. Process added or modified docs
        upserted_chunks = 0
        for path in plan.changed_or_new_paths:
            doc_id = path.stem
            doc_hash, _ = current_docs[doc_id]
            ext = path.suffix.lower()

            # Purge prior chunks for modified docs before inserting fresh ones
            delete_docs_from_qdrant(qdrant_client, collection_name, [doc_id])
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])

            if ext == ".docx":
                parsed_chunks = parse_docx_transcript(path)
            elif ext == ".pdf":
                parsed_chunks = pdf_parser(path)
            else:
                continue

            if parsed_chunks:
                embed_and_upsert(parsed_chunks)
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, file_name, doc_type,
                        section_type, section_header, chunk_index, chunk_hash, raw_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.doc_id,
                            c.file_name,
                            c.doc_type,
                            c.section_type,
                            c.section_header,
                            c.chunk_index,
                            c.chunk_hash,
                            c.raw_text,
                        )
                        for c in parsed_chunks
                    ],
                )
                upserted_chunks += len(parsed_chunks)

            _upsert_document_record(
                conn,
                doc_cols,
                doc_id=doc_id,
                file_name=path.name,
                file_path=path,
                doc_type=ext.lstrip("."),
                doc_hash=doc_hash,
                status="indexed",
            )

        summary = {
            "deleted_docs": len(plan.deleted_doc_ids),
            "unchanged_docs": len(plan.unchanged_doc_ids),
            "changed_or_new_docs": len(plan.changed_or_new_paths),
            "upserted_chunks": upserted_chunks,
        }

        _record_sync_run(
            conn,
            data_dir=data_path,
            collection_name=collection_name,
            **summary,
        )

        conn.execute("CHECKPOINT")
        return summary
    finally:
        conn.close()