from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CandidateChunk:
    chunk_id: str
    doc_id: str
    file_name: str
    raw_text: str
    rrf_score: float = 0.0
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseReranker(ABC):
    """Contract for reranking first-stage RRF candidates."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[CandidateChunk],
        top_n: int = 5,
    ) -> list[CandidateChunk]:
        """Score and return the top_n most relevant candidates for query."""
        raise NotImplementedError