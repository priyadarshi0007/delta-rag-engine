from dataclasses import dataclass, field


@dataclass
class Citation:
    """Source attribution for a chunk used in answer generation."""

    source_index: int
    chunk_id: str
    file_name: str
    section_header: str
    chunk_index: int
    score: float


@dataclass
class RAGResponse:
    """Grounded answer paired with retrieved source citations."""

    query: str
    answer: str
    model: str
    citations: list[Citation] = field(default_factory=list)