from dataclasses import dataclass
import hashlib
from typing import Iterable, Iterator

from src.ingestion.parser import ParsedBlock


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section_header: str
    raw_text: str
    token_estimate: int
    page_number: int | None = None


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars per token for English/technical text)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def chunk_blocks(
    doc_id: str,
    blocks: Iterable[ParsedBlock],
    chunk_size_tokens: int = 512,
    overlap_tokens: int = 64,
) -> Iterator[ChunkRecord]:
    """Streams overlapping chunks from parsed blocks while preserving section lineage."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than chunk_size_tokens")

    max_chars = chunk_size_tokens * 4
    overlap_chars = overlap_tokens * 4
    step_chars = max(1, max_chars - overlap_chars)

    chunk_index = 0
    for block in blocks:
        normalized = " ".join(block.text.split())
        if not normalized:
            continue

        start = 0
        text_len = len(normalized)
        while start < text_len:
            end = min(start + max_chars, text_len)
            piece = normalized[start:end].strip()
            if piece:
                digest_input = f"{doc_id}:{chunk_index}:{block.section_header}:{piece[:64]}"
                chunk_id = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]
                yield ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    section_header=block.section_header,
                    raw_text=piece,
                    token_estimate=estimate_tokens(piece),
                    page_number=block.page_number,
                )
                chunk_index += 1

            if end >= text_len:
                break
            start += step_chars