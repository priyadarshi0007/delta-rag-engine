from dataclasses import dataclass, replace

from src.generation.generator import GeminiGenerator
from src.agents.hallucination_detector import (
    HallucinationDetector,
    HallucinationReport,
)
from src.generation.types import RAGResponse
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.types import RetrievedChunk


@dataclass
class VerifiedRAGResult:
    response: RAGResponse
    report: HallucinationReport
    chunks: list[RetrievedChunk]
    was_revised: bool = False


class RAGPipeline:
    """End-to-end orchestrator: Hybrid RRF -> CrossEncoder Rerank -> GeminiGenerator -> HallucinationDetector."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        generator: GeminiGenerator | None = None,
        detector: HallucinationDetector | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever(reranker=CrossEncoderReranker())
        self.generator = generator or GeminiGenerator()
        self.detector = detector or HallucinationDetector()

    def ask(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_k: int = 25,
        allow_revision: bool = True,
    ) -> VerifiedRAGResult:
        chunks = self.retriever.retrieve(
            query=query,
            limit=limit,
            candidate_k=candidate_k,
        )
        draft = self.generator.generate(query=query, chunks=chunks)
        report = self.detector.verify(draft, chunks)
        was_revised = False

        # One-shot grounded revision if auditor flags minor citation drift or unsupported phrasing
        if allow_revision and report.recommended_action == "revise" and chunks:
            issues = report.unsupported_claims + report.citation_issues + report.contradictions
            feedback = "; ".join(issues) if issues else report.summary
            revision_query = (
                f"{query}\n\n"
                f"[Verification Feedback — fix these issues using ONLY the provided sources: {feedback}]"
            )
            draft = self.generator.generate(query=revision_query, chunks=chunks)
            report = self.detector.verify(draft, chunks)
            was_revised = True

        # Safe abstention if auditor recommends abstaining
        if report.recommended_action == "abstain":
            safe_answer = "Insufficient verified evidence in the indexed documents to answer this question reliably."
            if report.summary:
                safe_answer = f"{safe_answer} ({report.summary})"
            draft = replace(draft, answer=safe_answer)

        return VerifiedRAGResult(
            response=draft,
            report=report,
            chunks=chunks,
            was_revised=was_revised,
        )