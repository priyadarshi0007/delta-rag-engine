from __future__ import annotations

import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.agents.concept_research_agent import (
    DeepConceptAgent,
    DeepResearchReport,
    build_local_context,
)
from src.config import settings
from src.ingestion.run_index import index_chunked_documents
from src.ingestion.run_ingest import ingest_all
from src.generation.pipeline import RAGPipeline, VerifiedRAGResult
from src.storage.catalog import CatalogStore

load_dotenv()

st.set_page_config(
    page_title="Delta RAG Engine",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


@st.cache_resource
def get_research_agent() -> DeepConceptAgent:
    return DeepConceptAgent()


def _get_catalog_stats() -> dict[str, Any]:
    catalog = CatalogStore(settings.duckdb_path)
    try:
        counts = dict(catalog.summary_counts())
        total_chunks = catalog.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"status_counts": counts, "total_chunks": total_chunks}
    finally:
        catalog.close()


def _render_audit_and_sources(result: Any) -> None:
    audit = getattr(result, "audit", None)
    chunks = getattr(result, "chunks", None) or []

    if audit is not None:
        status = getattr(audit, "status", "UNKNOWN")
        confidence = getattr(audit, "confidence", None)
        revised = getattr(audit, "revised", False)
        summary = getattr(audit, "summary", "")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Audit Status", str(status))
        c2.metric("Confidence", f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "N/A")
        c3.metric("Auto-Revised", "Yes" if revised else "No")
        c4.metric("Retrieved Chunks", str(len(chunks)))

        if summary:
            st.caption(f"**Audit Summary:** {summary}")

    if chunks:
        with st.expander(f"Top Retrieved & Reranked Chunks ({len(chunks)})", expanded=False):
            for idx, ch in enumerate(chunks, start=1):
                file_name = getattr(ch, "file_name", None) or (ch.get("file_name") if isinstance(ch, dict) else "unknown")
                section = getattr(ch, "section_header", None) or (ch.get("section_header") if isinstance(ch, dict) else "")
                chunk_idx = getattr(ch, "chunk_index", None) if not isinstance(ch, dict) else ch.get("chunk_index", 0)
                score = getattr(ch, "score", None) if not isinstance(ch, dict) else ch.get("score")
                raw_text = getattr(ch, "raw_text", None) or (ch.get("raw_text") if isinstance(ch, dict) else "")

                score_label = f" | score: `{score:.4f}`" if isinstance(score, (int, float)) else ""
                st.markdown(f"**[{idx}] `{file_name}`** — *{section}* (chunk `{chunk_idx}`{score_label})")
                st.text(raw_text[:800])
                if idx < len(chunks):
                    st.divider()


def _render_research_report(report: DeepResearchReport) -> None:
    st.subheader(f"Extracted Concepts: {report.topic}")
    for c in report.concepts:
        st.markdown(f"**{c.name}** — {c.why_it_matters}")
        if c.search_queries:
            st.caption("Search queries: " + ", ".join(f"`{q}`" for q in c.search_queries))

    st.divider()
    st.subheader("Recommended Articles to Read")
    if not report.articles:
        st.info("No grounded web articles returned for this topic.")
    else:
        for art in report.articles:
            st.markdown(f"#### [{art.title}]({art.url})")
            st.caption(f"Concept: **{art.concept}** — *{art.why_read}*")
            st.write(art.summary)

    st.divider()
    st.subheader("Relevant Codebase Classes (`src/`)")
    if not report.class_summaries:
        st.info("No matching classes found in `src/`.")
    else:
        for cls in report.class_summaries:
            with st.expander(f"`{cls.class_name}` — `{cls.file_path}`", expanded=True):
                st.markdown(f"**Role:** {cls.role}")
                if cls.key_methods:
                    st.markdown("**Key Methods:** " + ", ".join(f"`{m}`" for m in cls.key_methods))
                st.write(cls.summary)


# --- Sidebar Controls ---
with st.sidebar:
    st.title("⚡ Delta RAG Engine")
    st.caption("Local-first Hybrid RAG + Verification + Deep Concept Agent")

    top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=12, value=5)
    candidate_k = st.slider("Candidate Pool (RRF + Rerank)", min_value=10, max_value=50, value=25)
    allow_revision = st.checkbox("Auto-revise on audit flag", value=True)

    st.divider()
    if st.button("Sync & Index `data/raw`", use_container_width=True):
        with st.spinner("Scanning, chunking, embedding, and upserting to Qdrant..."):
            ingest_all()
            index_chunked_documents()
            st.cache_resource.clear()
            st.session_state["query_cache"] = {}
        st.success("Sync & indexing complete!")

    if st.button("Clear Chat & Cache", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["query_cache"] = {}
        st.session_state["research_cache"] = {}
        st.session_state["active_research_report"] = None
        st.rerun()

    st.divider()
    try:
        stats = _get_catalog_stats()
        st.markdown("**Catalog Status**")
        st.json(stats)
    except Exception as exc:
        st.warning(f"Catalog unavailable: {exc}")


# --- Main Tabs ---
tab_chat, tab_research = st.tabs(["💬 RAG Chat", "🔬 Deep Concept Research"])

with tab_chat:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("query_cache", {})

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("result") is not None:
                _render_audit_and_sources(msg["result"])

    prompt = st.chat_input("Ask a question across your indexed docs, slides, and diagrams...")
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            cache_key = (prompt.strip(), top_k, candidate_k, allow_revision)
            if cache_key in st.session_state["query_cache"]:
                result, elapsed_sec = st.session_state["query_cache"][cache_key]
                st.caption(f"⚡ Served from session cache ({elapsed_sec:.2f}s)")
            else:
                pipeline = get_pipeline()
                t0 = time.perf_counter()
                with st.spinner("Retrieving, reranking, generating, and auditing..."):
                    result = pipeline.ask(
                        prompt,
                        limit=top_k,
                        candidate_k=candidate_k,
                        allow_revision=allow_revision,
                    )
                elapsed_sec = time.perf_counter() - t0
                st.session_state["query_cache"][cache_key] = (result, elapsed_sec)
                st.caption(f"⏱️ Completed in {elapsed_sec:.2f}s")

            answer_text = getattr(getattr(result, "response", None), "answer", str(result))
            st.markdown(answer_text)
            _render_audit_and_sources(result)

            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "result": result,
                }
            )

with tab_research:
    st.markdown(
        "Extract key concepts from your topic (optionally grounded in your local RAG chunks), "
        "discover recommended articles via Google Search grounding, and summarize relevant `src/` classes."
    )
    research_topic = st.text_input(
        "Research topic",
        placeholder="e.g., Hybrid RAG retrieval with RRF and cross-encoder reranking",
        key="research_topic_input",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        max_concepts = st.slider(
            "Max concepts to extract",
            min_value=1,
            max_value=6,
            value=3,
            key="research_max_concepts",
        )
    with c_right:
        use_local_rag = st.checkbox(
            "Ground with local RAG chunks",
            value=True,
            key="research_use_local_rag",
        )

    st.session_state.setdefault("research_cache", {})

    if st.button("Run Deep Research", type="primary", disabled=not research_topic.strip()):
        cache_key = (research_topic.strip(), max_concepts, use_local_rag)
        if cache_key not in st.session_state["research_cache"]:
            pipeline = get_pipeline()
            agent = get_research_agent()
            local_ctx = (
                build_local_context(pipeline, research_topic.strip())
                if use_local_rag
                else ""
            )
            with st.spinner("Extracting concepts, searching web articles, and summarizing src/ classes..."):
                report = agent.run(
                    topic=research_topic.strip(),
                    local_context=local_ctx,
                    code_dir="src",
                    max_concepts=max_concepts,
                )
            st.session_state["research_cache"][cache_key] = report

        st.session_state["active_research_report"] = st.session_state["research_cache"][cache_key]

    active_report = st.session_state.get("active_research_report")
    if active_report is not None:
        _render_research_report(active_report)