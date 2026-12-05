from pathlib import Path

from src.ingestion.docx_parser import ParsedChunk, normalize_text, sha256_text


def adapt_pdf_to_parsed_chunks(
    path: Path,
    raw_pdf_chunks: list[dict],
) -> list[ParsedChunk]:
    """Convert existing PDF chunk dicts into ParsedChunk instances for delta_sync."""
    doc_id = path.stem
    file_name = path.name
    out: list[ParsedChunk] = []

    for idx, item in enumerate(raw_pdf_chunks):
        page_num = item.get("page_number")
        header = item.get("section_header") or (
            f"Page {page_num}" if page_num is not None else "PDF Content"
        )
        body = normalize_text(item.get("text") or item.get("raw_text") or "")
        if not body:
            continue

        enriched_text = f"[{file_name} | {header}]\n{body}"
        c_hash = sha256_text(enriched_text)
        chunk_id = f"{doc_id}::chunk_{idx:04d}"

        out.append(
            ParsedChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                file_name=file_name,
                doc_type="pdf",
                section_type="body",
                section_header=header,
                chunk_index=idx,
                raw_text=enriched_text,
                chunk_hash=c_hash,
                metadata={
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "doc_type": "pdf",
                    "section_type": "body",
                    "section_header": header,
                    "page_number": page_num,
                    "chunk_index": idx,
                    "chunk_hash": c_hash,
                },
            )
        )

    return out