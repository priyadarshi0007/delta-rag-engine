from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """Hydrated chunk returned by a retriever."""

    chunk_id: str
    doc_id: str
    file_name: str
    section_header: str
    chunk_index: int
    raw_text: str
    score: float
    sources: list[str] = field(default_factory=list)