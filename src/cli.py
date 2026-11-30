import argparse
import json
import sys
from typing import Sequence

from dotenv import load_dotenv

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


def _print_response(
    resp: RAGResponse,
    chunks: Sequence[RetrievedChunk],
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
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_response(resp=resp, chunks=chunks, show_context=args.show_context)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())