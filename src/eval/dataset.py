from dataclasses import dataclass, field


@dataclass
class EvalCase:
    """Single benchmark test case for retrieval and generation evaluation."""

    case_id: str
    query: str
    expected_files: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    unanswerable: bool = False


STARTER_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="h41_reserve_factors",
        query="What are the main factors supplying reserve funds in the Federal Reserve H.4.1 release?",
        expected_files=["h41.pdf"],
        expected_keywords=["Reserve Bank credit", "Gold stock", "Treasury currency"],
    ),
    EvalCase(
        case_id="runbook_duckdb_counts",
        query="What does the quick hotfix note say to verify for DuckDB?",
        expected_files=["short_runbook.md"],
        expected_keywords=["DuckDB", "row counts"],
    ),
    EvalCase(
        case_id="imf_annual_report_2026",
        query="What global economic developments or themes are covered in the 2026 IMF Annual Report?",
        expected_files=["english-imf-annual-report-2026.pdf"],
        expected_keywords=["IMF", "2026"],
    ),
    EvalCase(
        case_id="scientific_pdf_benchmarking",
        query="How are heterogeneous scientific PDF documents benchmarked?",
        expected_files=["Benchmarking THeterogeneous_Scientific_PDF_Documents.pdf"],
        expected_keywords=["scientific", "PDF"],
    ),
    EvalCase(
        case_id="out_of_scope_abstention",
        query="What is the current stock price of NVIDIA today?",
        expected_files=[],
        expected_keywords=[],
        unanswerable=True,
    ),
]