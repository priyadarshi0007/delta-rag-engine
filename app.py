import importlib
import runpy
import streamlit as st

from src.config import settings
from src.generation.pipeline import RAGPipeline, VerifiedRAGResult
from src.ingestion.run_ingest import ingest_all
from src.storage.catalog import CatalogStore

st.set_page_config(
    page_title="delta-rag-engine",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading RAG pipeline and cross-encoder...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def _run_index_step() -> None:
    mod = importlib.import_module("src.ingestion.run_index")
    fn = getattr(mod, "index_chunked_documents", None)
    if callable(fn):
        fn()
    else:
        runpy.run_module("src.ingestion.run_index", run_name="__main__")


def get_catalog_stats() -> tuple[dict[str, int], int]:
    catalog = CatalogStore(settings.duckdb_path)
    try:
        status_counts = catalog.summary_counts()
        chunk_count = catalog.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return status_counts, chunk_count
    finally:
        catalog.close()


def render_audit_and_sources(result: VerifiedRAGResult) -> None:
    report = result.report
    action_badge = {
        "pass": "✅ PASS",
        "revise": "⚠️ REVISED",
        "abstain": "🛑 ABSTAIN",
    }.get(report.recommended_action, report.recommended_action.upper())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Audit Status", action_badge)
    col2.metric("Confidence", f"{report.confidence:.2f}")
    col3.metric("Auto-Revised", "Yes" if result.was_revised else "No")
    col4.metric("Cited Sources", str(len(report.cited_indices)))

    with st.expander("Hallucination Audit & Retrieved Chunks", expanded=False):
        st.markdown(f"**Audit Summary:** {report.summary or 'No summary returned.'}")
        if report.unsupported_claims:
            st.warning("Unsupported claims: " + "; ".join(report.unsupported_claims))
        if report.citation_issues:
            st.warning("Citation issues: " + "; ".join(report.citation_issues))
        if report.contradictions:
            st.error("Contradictions: " + "; ".join(report.contradictions))

        if result.chunks:
            st.markdown("---")
            st.markdown("**Top Retrieved & Reranked Chunks**")
            for idx, chunk in enumerate(result.chunks, start=1):
                st.markdown(
                    f"**[{idx}] `{chunk.file_name}`** — *{chunk.section_header}* "
                    f"(chunk `{chunk.chunk_index}`)"
                )
                st.code(chunk.raw_text, language=None)


# --- Sidebar: Corpus Status, Sync Trigger & Retrieval Controls ---
with st.sidebar:
    st.title("delta-rag-engine")
    st.caption("Hybrid RRF + Cross-Encoder + Grounded Audit")

    st.subheader("Retrieval Settings")
    top_k = st.slider("Top-K Chunks to Generator", min_value=2, max_value=10, value=5)
    candidate_k = st.slider("RRF Candidate Pool", min_value=10, max_value=50, value=25)
    allow_revision = st.toggle("Auto-Revise on Citation Drift", value=True)

    st.divider()
    st.subheader("Corpus & Indexing")
    try:
        counts, total_chunks = get_catalog_stats()
        st.write(f"**Total Indexed Chunks:** `{total_chunks}`")
        st.json(counts)
    except Exception as exc:
        st.info(f"Catalog not initialized yet: {exc}")

    if st.button("Sync & Index `data/raw`", width="stretch"):
        with st.status("Running ingestion and embedding...", expanded=True) as status:
            st.write("Scanning, parsing, and chunking new/modified files...")
            ingest_all()
            st.write("Embedding chunks and upserting into Qdrant...")
            _run_index_step()
            get_pipeline.clear()
            status.update(label="Sync & index complete!", state="complete", expanded=False)
        st.rerun()

    if st.button("Clear Chat History", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# --- Main Chat Interface ---
st.header("Enterprise Technical & Policy Q&A")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("result") is not None:
            render_audit_and_sources(msg["result"])

prompt = st.chat_input("Ask a question about RxBridge, guardrails, or indexed docs...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        pipeline = get_pipeline()
        with st.spinner("Retrieving, reranking, generating, and auditing..."):
            result = pipeline.ask(
                prompt,
                limit=top_k,
                candidate_k=candidate_k,
                allow_revision=allow_revision,
            )
        st.markdown(result.response.answer)
        render_audit_and_sources(result)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.response.answer,
            "result": result,
        }
    )