from collections import defaultdict
from dataclasses import replace
import re
from typing import Sequence

import duckdb

from src.config import settings
from src.retrieval.reranker_base import BaseReranker, CandidateChunk
from src.retrieval.types import RetrievedChunk
from src.retrieval.vector_retriever import VectorRetriever


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    """Removes duplicate chunk_ids while keeping each ID's first (best) rank."""
    seen: set[str] = set()
    unique_ids: list[str] = []
    for cid in ids:
        if cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)
    return unique_ids


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuses multiple ranked lists of chunk_ids using Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        unique_ranking = _dedupe_preserve_order(ranking)
        for rank_idx, chunk_id in enumerate(unique_ranking):
            scores[chunk_id] += 1.0 / (k + rank_idx + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Combines VectorRetriever and BM25 lexical search via RRF, with optional reranking."""

    def __init__(
        self,
        vector_retriever: VectorRetriever | None = None,
        duckdb_path: str | None = None,
        rrf_k: int = 60,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.vector_retriever = vector_retriever or VectorRetriever(duckdb_path=duckdb_path)
        self.duckdb_path = str(duckdb_path or settings.duckdb_path)
        self.rrf_k = rrf_k
        self.reranker = reranker
        self._corpus = self._load_corpus()

    def _load_corpus(self) -> dict[str, dict]:
        con = duckdb.connect(self.duckdb_path, read_only=True)
        try:
            rows = con.execute(
                """
                SELECT
                    c.chunk_id,
                    c.doc_id,
                    d.file_name,
                    c.section_header,
                    c.chunk_index,
                    c.raw_text
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                """
            ).fetchall()
        finally:
            con.close()

        corpus: dict[str, dict] = {}
        for chunk_id, doc_id, file_name, section_header, chunk_index, raw_text in rows:
            tokens = _tokenize(f"{file_name} {section_header} {raw_text}")
            tf: dict[str, int] = defaultdict(int)
            for tok in tokens:
                tf[tok] += 1

            corpus[chunk_id] = {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "file_name": file_name,
                "section_header": section_header,
                "chunk_index": chunk_index,
                "raw_text": raw_text,
                "tokens": tokens,
                "tf": tf,
            }
        return corpus

    def _bm25_rank(
        self,
        query: str,
        top_n: int = 20,
        b: float = 0.75,
        k1: float = 1.5,
    ) -> list[str]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self._corpus:
            return []

        n_docs = len(self._corpus)
        avg_dl = sum(len(item["tokens"]) for item in self._corpus.values()) / n_docs or 1.0

        df: dict[str, int] = defaultdict(int)
        for item in self._corpus.values():
            for tok in set(item["tokens"]):
                df[tok] += 1

        scored: list[tuple[str, float]] = []
        unique_q_tokens = set(q_tokens)
        for cid, item in self._corpus.items():
            dl = len(item["tokens"])
            score = 0.0
            for tok in unique_q_tokens:
                if tok not in item["tf"]:
                    continue
                tf = item["tf"][tok]
                idf = max(0.0, ((n_docs - df[tok] + 0.5) / (df[tok] + 0.5)))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((cid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return _dedupe_preserve_order([cid for cid, _ in scored[:top_n]])

    def _to_retrieved_chunk(
        self,
        chunk_id: str,
        rrf_score: float,
        sources: list[str],
        vec_by_id: dict[str, RetrievedChunk],
    ) -> RetrievedChunk | None:
        if chunk_id in vec_by_id:
            base = vec_by_id[chunk_id]
            return RetrievedChunk(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                file_name=base.file_name,
                section_header=base.section_header,
                chunk_index=base.chunk_index,
                raw_text=base.raw_text,
                score=rrf_score,
                sources=sources,
            )
        if chunk_id in self._corpus:
            item = self._corpus[chunk_id]
            return RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=item["doc_id"],
                file_name=item["file_name"],
                section_header=item["section_header"],
                chunk_index=item["chunk_index"],
                raw_text=item["raw_text"],
                score=rrf_score,
                sources=sources or ["bm25"],
            )
        return None

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        candidate_k: int = 20,
        reranker: BaseReranker | None = None,
    ) -> list[RetrievedChunk]:
        if limit <= 0:
            return []

        active_reranker = reranker if reranker is not None else self.reranker
        pool_k = max(candidate_k, limit * 3) if active_reranker is not None else max(candidate_k, limit)

        vec_hits = self.vector_retriever.retrieve(query, limit=pool_k)
        vec_ids = _dedupe_preserve_order([h.chunk_id for h in vec_hits])
        bm25_ids = _dedupe_preserve_order(self._bm25_rank(query, top_n=pool_k))

        vec_id_set = set(vec_ids)
        bm25_id_set = set(bm25_ids)
        vec_by_id: dict[str, RetrievedChunk] = {}
        for h in vec_hits:
            if h.chunk_id not in vec_by_id:
                vec_by_id[h.chunk_id] = h

        fused = reciprocal_rank_fusion([vec_ids, bm25_ids], k=self.rrf_k)

        rrf_candidates: list[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()
        for cid, rrf_score in fused:
            if cid in seen_chunk_ids:
                continue
            sources: list[str] = []
            if cid in vec_id_set:
                sources.append("vector")
            if cid in bm25_id_set:
                sources.append("bm25")

            chunk = self._to_retrieved_chunk(cid, rrf_score, sources, vec_by_id)
            if chunk is not None:
                rrf_candidates.append(chunk)
                seen_chunk_ids.add(cid)

            if len(rrf_candidates) >= pool_k:
                break

        if active_reranker is None or not rrf_candidates:
            return rrf_candidates[:limit]

        rerank_inputs = [
            CandidateChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                file_name=c.file_name,
                raw_text=c.raw_text,
                rrf_score=c.score,
                metadata={
                    "section_header": c.section_header,
                    "chunk_index": c.chunk_index,
                    "sources": list(c.sources),
                },
            )
            for c in rrf_candidates
        ]

        reranked = active_reranker.rerank(query=query, candidates=rerank_inputs, top_n=limit)
        by_id = {c.chunk_id: c for c in rrf_candidates}

        final_results: list[RetrievedChunk] = []
        for item in reranked:
            orig = by_id.get(item.chunk_id)
            if orig is None:
                continue
            updated_sources = list(orig.sources)
            if item.rerank_score is not None and "reranked" not in updated_sources:
                updated_sources.append("reranked")

            final_score = item.rerank_score if item.rerank_score is not None else orig.score
            final_results.append(
                replace(
                    orig,
                    score=final_score,
                    sources=updated_sources,
                )
            )

        return final_results