import hashlib
from pathlib import Path
from typing import Iterator

from src.config import settings
from src.storage.catalog import CatalogStore

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".md",
    ".markdown",
    ".txt",
    ".docx",
    ".pptx",
    ".jpg",
    ".jpeg",
    ".png",
}


def compute_sha256(file_path: Path, chunk_size: int = 8192) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while block := f.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def make_doc_id(file_path: Path, root_dir: Path) -> str:
    rel_posix = file_path.relative_to(root_dir).as_posix()
    return hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:16]


def iter_source_files(source_dir: Path) -> Iterator[Path]:
    if not source_dir.exists():
        return
    for path in sorted(source_dir.rglob("*")):
        if (
            path.is_file()
            and not path.name.startswith("~$")
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ):
            yield path


def run_scan(source_dir: Path | None = None, db_path: Path | None = None) -> dict[str, int]:
    src = source_dir or settings.raw_data_dir
    src.mkdir(parents=True, exist_ok=True)
    catalog = CatalogStore(db_path or settings.duckdb_path)

    existing = catalog.get_existing_hashes()
    stats = {"new": 0, "modified": 0, "unchanged": 0}

    try:
        for file_path in iter_source_files(src):
            doc_id = make_doc_id(file_path, src)
            file_hash = compute_sha256(file_path)
            size_bytes = file_path.stat().st_size
            rel_path = file_path.relative_to(settings.project_root).as_posix()

            prev = existing.get(doc_id)
            if prev is None:
                catalog.upsert_document(
                    doc_id=doc_id,
                    file_path=rel_path,
                    file_name=file_path.name,
                    sha256_hash=file_hash,
                    file_size_bytes=size_bytes,
                    status="discovered",
                )
                stats["new"] += 1
            elif prev[0] != file_hash:
                catalog.delete_chunks_for_doc(doc_id)
                catalog.upsert_document(
                    doc_id=doc_id,
                    file_path=rel_path,
                    file_name=file_path.name,
                    sha256_hash=file_hash,
                    file_size_bytes=size_bytes,
                    status="discovered",
                )
                stats["modified"] += 1
            else:
                stats["unchanged"] += 1

        return stats
    finally:
        catalog.close()


if __name__ == "__main__":
    result = run_scan()
    print(f"Scan complete: {result}")
    