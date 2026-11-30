import argparse
import json
import sys
from typing import Sequence

from dotenv import load_dotenv

from src.agents import HallucinationDetector, HallucinationReport
from src.generation import GeminiGenerator, RAGResponse
from src.retrieval import HybridRetriever, RetrievedChunk, VectorRetriever


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="delta-rag-engine",
        description="Query delta-rag-engine with grounded retrieval and source citations.",
    )
    parser.add_argument(
        "query",
        nargs="+",
        help="Question or search query to ask against the indexed corpus.",
    )
    parser.add_argument(
        "--retriever",
        choices=["hybrid", "vector"],
        default="hybrid",
        help="Retrieval strategy to use (default: hybrid).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help="Number of top chunks to retrieve (default: 4).",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.5-flash",
        help="Primary Gemini model for answer synthesis (default: gemini-3.5-flash).",
    )
    parser.add_argument(
        "--fallback-model",
        default="gemini-3.7-flash",
        help="Fallback Gemini model if primary fails transiently (default: gemini-3.7-flash).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Generation temperature (default: 0.2).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run HallucinationDetector to verify citations, contradictions, and confidence.",
    )
    parser.add_argument(
        "--verifier-model",
        default=None,
        help="Model for HallucinationDetector (defaults to --model).",
    )
    parser.add_argument(
        "--strict-grounding",
        action="store_true",
        help="If verification recommends 'abstain', replace answer with an abstention notice.",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunk previews alongside citations.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output structured JSON instead of formatted text.",
    )
    return parser


def _retrieve_chunks(query: str, strategy: str, limit: int) -> list[RetrievedChunk]:
    if strategy == "vector":
        retriever = VectorRetriever()
        return retriever.retrieve(query, limit=limit)
    retriever = HybridRetriever()
    return retriever.retrieve(query, limit=limit)


def _generate_with_fallback(
    query: str,
    chunks: Sequence[RetrievedChunk],
    model: str,
    fallback_model: str | None,
    temperature: float,
) -> RAGResponse:
    primary = GeminiGenerator(model=model, temperature=temperature)
    try:
        return primary.generate(query, chunks)
    except Exception as exc:
        if not fallback_model or fallback_model == model:
            raise
        print(
            f"[WARN] Primary model '{model}' failed ({exc}); "
            f"retrying with fallback model '{fallback_model}'...",
            file=sys.stderr,
        )
        fallback = GeminiGenerator(model=fallback_model, temperature=temperature)
        return fallback.generate(query, chunks)


def _apply_strict_grounding(resp: RAGResponse, report: HallucinationReport) -> RAGResponse:
    if report.recommended_action == "abstain":
        reason = report.summary or "The retrieved context does not sufficiently support a reliable answer."
        abstention_answer = (
            f"I cannot provide a verified answer based on the retrieved context. ({reason})"
        )
        return RAGResponse(
            query=resp.query,
            answer=abstention_answer,
            model=resp.model,
            citations=resp.citations,
        )
    return resp


def _print_response(
    resp: RAGResponse,
    chunks: Sequence[RetrievedChunk],
    report: HallucinationReport | None = None,
    show_context: bool = False,
) -> None:
    print(f"Model: {resp.model}")
    print("\n=== ANSWER ===")
    print(resp.answer)

    print("\n=== CITATIONS ===")
    if not resp.citations:
        print("No citations.")
    else:
        for citation in resp.citations:
            print(
                f"[{citation.source_index}] {citation.file_name} | "
                f"{citation.section_header} | chunk={citation.chunk_index} "
                f"(score={citation.score:.4f})"
            )

    if report is not None:
        print("\n=== GROUNDING VERIFICATION ===")
        print(f"Grounded           : {report.is_grounded}")
        print(f"Confidence         : {report.confidence:.2f}")
        print(f"Recommended Action : {report.recommended_action}")
        if report.cited_indices:
            print(f"Cited Sources      : {report.cited_indices}")
        if report.invalid_citation_indices:
            print(f"Invalid Citations  : {report.invalid_citation_indices}")
        if report.unsupported_claims:
            print(f"Unsupported Claims : {report.unsupported_claims}")
        if report.citation_issues:
            print(f"Citation Issues    : {report.citation_issues}")
        if report.contradictions:
            print(f"Contradictions     : {report.contradictions}")
        if report.summary:
            print(f"Summary            : {report.summary}")

    if show_context and chunks:
        print("\n=== RETRIEVED CONTEXT ===")
        for idx, chunk in enumerate(chunks, start=1):
            snippet = " ".join(chunk.raw_text.split())[:240]
            sources = ", ".join(chunk.sources) if chunk.sources else "vector"
            print(f"[{idx}] ({sources}) {chunk.file_name} — {snippet}...")


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    query = " ".join(args.query).strip()
    if not query:
        parser.error("Query cannot be empty.")

    chunks = _retrieve_chunks(query=query, strategy=args.retriever, limit=args.limit)
    resp = _generate_with_fallback(
        query=query,
        chunks=chunks,
        model=args.model,
        fallback_model=args.fallback_model,
        temperature=args.temperature,
    )

    report: HallucinationReport | None = None
    if args.verify or args.strict_grounding:
        verifier_model = args.verifier_model or args.model
        detector = HallucinationDetector(
            model=verifier_model,
            fallback_model=args.fallback_model,
        )
        report = detector.verify(resp, chunks)
        if args.strict_grounding:
            resp = _apply_strict_grounding(resp, report)

    if args.as_json:
        payload = {
            "query": resp.query,
            "retriever": args.retriever,
            "model": resp.model,
            "answer": resp.answer,
            "citations": [
                {
                    "source_index": c.source_index,
                    "chunk_id": c.chunk_id,
                    "file_name": c.file_name,
                    "section_header": c.section_header,
                    "chunk_index": c.chunk_index,
                    "score": c.score,
                }
                for c in resp.citations
            ],
            "verification": (
                {
                    "is_grounded": report.is_grounded,
                    "confidence": report.confidence,
                    "recommended_action": report.recommended_action,
                    "cited_indices": report.cited_indices,
                    "invalid_citation_indices": report.invalid_citation_indices,
                    "unsupported_claims": report.unsupported_claims,
                    "citation_issues": report.citation_issues,
                    "contradictions": report.contradictions,
                    "summary": report.summary,
                }
                if report is not None
                else None
            ),
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_response(
            resp=resp,
            chunks=chunks,
            report=report,
            show_context=args.show_context,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())