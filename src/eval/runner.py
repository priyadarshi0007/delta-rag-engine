import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from src.eval.dataset import EvalCase, STARTER_EVAL_CASES
from src.eval.metrics import CaseEvalResult, evaluate_generation, evaluate_retrieval
from src.generation import GeminiGenerator
from src.retrieval import HybridRetriever, VectorRetriever


def run_evaluation(
    cases: Sequence[EvalCase] = STARTER_EVAL_CASES,
    strategy: str = "hybrid",
    top_k: int = 4,
    with_generation: bool = False,
    model: str = "gemini-3.5-flash",
    output_path: str | None = "storage/eval_report.json",
) -> list[CaseEvalResult]:
    load_dotenv()

    retriever = VectorRetriever() if strategy == "vector" else HybridRetriever()
    generator = GeminiGenerator(model=model) if with_generation else None

    results: list[CaseEvalResult] = []
    for case in cases:
        chunks = retriever.retrieve(case.query, limit=top_k)
        file_hit, mrr, kw_recall = evaluate_retrieval(case, chunks)

        citation_valid: bool | None = None
        abstention_passed: bool | None = None
        answer_preview = ""

        if generator is not None:
            resp = generator.generate(case.query, chunks)
            citation_valid, abstention_passed = evaluate_generation(case, resp)
            answer_preview = " ".join(resp.answer.split())[:160]

        results.append(
            CaseEvalResult(
                case_id=case.case_id,
                query=case.query,
                unanswerable=case.unanswerable,
                file_hit_at_k=file_hit,
                mrr=mrr,
                keyword_recall=kw_recall,
                retrieved_files=[c.file_name for c in chunks],
                citation_valid=citation_valid,
                abstention_passed=abstention_passed,
                answer_preview=answer_preview,
            )
        )

    _print_summary(strategy=strategy, top_k=top_k, results=results, with_generation=with_generation)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"\nSaved detailed report to {out}")

    return results


def _print_summary(
    strategy: str,
    top_k: int,
    results: Sequence[CaseEvalResult],
    with_generation: bool,
) -> None:
    answerable = [r for r in results if not r.unanswerable]
    unanswerable = [r for r in results if r.unanswerable]

    avg_hit = sum(r.file_hit_at_k for r in answerable) / len(answerable) if answerable else 0.0
    avg_mrr = sum(r.mrr for r in answerable) / len(answerable) if answerable else 0.0
    avg_kw = sum(r.keyword_recall for r in answerable) / len(answerable) if answerable else 0.0

    print(f"\n=== EVAL SUMMARY (retriever={strategy}, top_k={top_k}) ===")
    print(f"Answerable cases : {len(answerable)}")
    print(f"File Hit@{top_k}       : {avg_hit:.2%}")
    print(f"Mean Recip. Rank : {avg_mrr:.4f}")
    print(f"Keyword Recall   : {avg_kw:.2%}")

    if with_generation:
        cit_scores = [r.citation_valid for r in answerable if r.citation_valid is not None]
        abs_scores = [r.abstention_passed for r in unanswerable if r.abstention_passed is not None]
        if cit_scores:
            print(f"Citation Grounded: {sum(cit_scores)}/{len(cit_scores)}")
        if abs_scores:
            print(f"Abstention Passed: {sum(abs_scores)}/{len(abs_scores)}")

    print("\n--- Per-Case Breakdown ---")
    for r in results:
        extra = ""
        if with_generation:
            if r.unanswerable:
                extra = f" | abstained={r.abstention_passed}"
            else:
                extra = f" | cited={r.citation_valid}"
        print(
            f"[{r.case_id}] hit@{top_k}={r.file_hit_at_k:.0f} | mrr={r.mrr:.2f} | "
            f"kw={r.keyword_recall:.2f}{extra} | files={r.retrieved_files}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate delta-rag-engine retrieval and generation.")
    parser.add_argument("--retriever", choices=["hybrid", "vector"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--with-generation", action="store_true", help="Also evaluate Gemini synthesis & citations.")
    parser.add_argument("--model", default="gemini-3.5-flash")
    parser.add_argument("--output", default="storage/eval_report.json")
    args = parser.parse_args()

    run_evaluation(
        strategy=args.retriever,
        top_k=args.top_k,
        with_generation=args.with_generation,
        model=args.model,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())