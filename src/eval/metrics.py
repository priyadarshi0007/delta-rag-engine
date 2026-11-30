from dataclasses import dataclass, field
from typing import Sequence

from src.eval.dataset import EvalCase
from src.generation.types import RAGResponse
from src.retrieval.types import RetrievedChunk

ABSTENTION_PHRASES = (
    "does not contain",
    "do not contain",
    "not enough information",
    "no information available",
    "there is no information",
    "cannot find",
    "could not find",
    "no relevant",
    "not mentioned",
    "not provided in the context",
    "insufficient information",
)


@dataclass
class CaseEvalResult:
    case_id: str
    query: str
    unanswerable: bool
    file_hit_at_k: float
    mrr: float
    keyword_recall: float
    retrieved_files: list[str] = field(default_factory=list)
    citation_valid: bool | None = None
    abstention_passed: bool | None = None
    answer_preview: str = ""


def evaluate_retrieval(case: EvalCase, chunks: Sequence[RetrievedChunk]) -> tuple[float, float, float]:
    """Computes (file_hit@k, MRR, keyword_recall) for a single EvalCase."""
    if case.unanswerable:
        return 1.0, 1.0, 1.0

    expected_set = {f.lower() for f in case.expected_files}
    retrieved_files = [c.file_name.lower() for c in chunks]

    file_hit = 1.0 if any(f in expected_set for f in retrieved_files) else 0.0

    mrr = 0.0
    for rank_idx, fname in enumerate(retrieved_files, start=1):
        if fname in expected_set:
            mrr = 1.0 / rank_idx
            break

    if not case.expected_keywords:
        keyword_recall = 1.0
    else:
        combined_text = " ".join(c.raw_text.lower() for c in chunks)
        matched = sum(1 for kw in case.expected_keywords if kw.lower() in combined_text)
        keyword_recall = matched / len(case.expected_keywords)

    return file_hit, mrr, keyword_recall


def evaluate_generation(case: EvalCase, response: RAGResponse) -> tuple[bool, bool | None]:
    """Checks citation formatting/grounding and abstention behavior on unanswerable queries."""
    answer_lower = response.answer.lower()

    if case.unanswerable:
        abstained = any(phrase in answer_lower for phrase in ABSTENTION_PHRASES)
        return True, abstained

    expected_set = {f.lower() for f in case.expected_files}
    cited_files = {c.file_name.lower() for c in response.citations}
    has_inline_citation = any(f"[{c.source_index}]" in response.answer for c in response.citations)
    citation_matches_expected = bool(expected_set & cited_files) if expected_set else True

    return (has_inline_citation and citation_matches_expected), None