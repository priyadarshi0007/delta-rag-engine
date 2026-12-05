from dataclasses import replace
import logging
from typing import Any

from src.retrieval.reranker_base import BaseReranker, CandidateChunk

logger = logging.getLogger(__name__)


def _select_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker over RRF-fused candidate chunks."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
        max_chars: int = 1800,
        device: str | None = None,
        fallback_to_rrf: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_chars = max_chars
        self.device = _select_device(device)
        self.fallback_to_rrf = fallback_to_rrf
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def _prepare_pair_text(self, chunk: CandidateChunk) -> str:
        text = chunk.raw_text
        if len(text) <= self.max_chars:
            return text
        # Keep the leading [metadata header] and tail/head of long chunks within token budget
        return text[: self.max_chars]

    def rerank(
        self,
        query: str,
        candidates: list[CandidateChunk],
        top_n: int = 5,
    ) -> list[CandidateChunk]:
        if not candidates or top_n <= 0:
            return []

        cleaned_query = " ".join(query.split()).strip()
        if not cleaned_query:
            return sorted(candidates, key=lambda c: c.rrf_score, reverse=True)[:top_n]

        try:
            model = self._get_model()
            pairs = [(cleaned_query, self._prepare_pair_text(c)) for c in candidates]
            raw_scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            scores = [float(s) for s in raw_scores]

            rescored = [
                replace(
                    chunk,
                    rerank_score=score,
                    metadata={**chunk.metadata, "rerank_score": score},
                )
                for chunk, score in zip(candidates, scores)
            ]
            rescored.sort(
                key=lambda c: (
                    c.rerank_score if c.rerank_score is not None else float("-inf"),
                    c.rrf_score,
                ),
                reverse=True,
            )
            return rescored[:top_n]

        except Exception as exc:
            logger.warning(
                "CrossEncoderReranker failed (%s); falling back to RRF order: %s",
                self.model_name,
                exc,
            )
            if not self.fallback_to_rrf:
                raise
            rrf_sorted = sorted(candidates, key=lambda c: c.rrf_score, reverse=True)
            return rrf_sorted[:top_n]