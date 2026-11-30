from dataclasses import dataclass, field
import json
import re
import time
from typing import Sequence

from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.generation.types import RAGResponse
from src.retrieval.types import RetrievedChunk

VERIFIER_SYSTEM_INSTRUCTION = """You are a strict RAG grounding and hallucination auditor.
Given a user question, retrieved source chunks ([Source 1], [Source 2], ...), and a draft answer:
1. Check whether every factual claim and inline citation ([1], [2], etc.) in the draft answer is supported by the cited or provided source chunks.
2. Flag unsupported claims, fabricated numbers/entities, or mismatched citations.
3. Check whether the sources contradict each other or if the answer conflicts with the sources.
4. Assign a confidence score between 0.0 and 1.0 and a recommended action:
   - "pass": grounded, accurate citations, no major contradictions.
   - "revise": minor unsupported phrasing or citation drift that can be tightened/re-checked.
   - "abstain": major hallucination, contradiction, or insufficient context to answer reliably.

Respond ONLY with valid JSON matching this schema:
{
  "is_grounded": boolean,
  "confidence": number,
  "recommended_action": "pass" | "revise" | "abstain",
  "unsupported_claims": [string],
  "citation_issues": [string],
  "contradictions": [string],
  "summary": string
}"""


@dataclass
class HallucinationReport:
    """Audit result for a RAGResponse against retrieved source chunks."""

    is_grounded: bool
    confidence: float
    recommended_action: str
    cited_indices: list[int] = field(default_factory=list)
    invalid_citation_indices: list[int] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    citation_issues: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    summary: str = ""


def _extract_cited_indices(answer: str) -> list[int]:
    matches = re.findall(r"\[(\d+)\]", answer)
    seen: list[int] = []
    for raw in matches:
        idx = int(raw)
        if idx not in seen:
            seen.append(idx)
    return seen


def _format_audit_payload(
    query: str,
    answer: str,
    chunks: Sequence[RetrievedChunk],
) -> str:
    source_blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        source_blocks.append(
            f"[Source {i}] ({c.file_name} | {c.section_header} | chunk={c.chunk_index})\n{c.raw_text}"
        )
    sources_text = "\n\n---\n\n".join(source_blocks) if source_blocks else "(No source chunks retrieved)"
    return (
        f"Question:\n{query}\n\n"
        f"Draft Answer:\n{answer}\n\n"
        f"Retrieved Sources:\n{sources_text}"
    )


def _parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class HallucinationDetector:
    """Verifies citations, detects contradictions, and rates answer confidence."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash",
        fallback_model: str | None = "gemini-3.7-flash",
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model
        self.max_retries = max_retries
        self.client = genai.Client()

    def _call_verifier(self, prompt: str) -> str:
        models_to_try = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            models_to_try.append(self.fallback_model)

        config = types.GenerateContentConfig(
            system_instruction=VERIFIER_SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
        )

        last_err: Exception | None = None
        for m in models_to_try:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = self.client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config=config,
                    )
                    if resp.text:
                        return resp.text
                except APIError as exc:
                    last_err = exc
                    if exc.code in (400, 404):
                        break
                    if attempt < self.max_retries:
                        time.sleep(float(2 ** attempt))

        if last_err is not None:
            raise last_err
        return "{}"

    def verify(
        self,
        response: RAGResponse,
        chunks: Sequence[RetrievedChunk],
    ) -> HallucinationReport:
        """Audits `response` against `chunks` and returns a HallucinationReport."""
        cited_indices = _extract_cited_indices(response.answer)
        valid_max_idx = len(chunks)
        invalid_indices = [i for i in cited_indices if i < 1 or i > valid_max_idx]

        if not chunks:
            return HallucinationReport(
                is_grounded=False,
                confidence=0.0,
                recommended_action="abstain",
                cited_indices=cited_indices,
                invalid_citation_indices=invalid_indices,
                citation_issues=["No source chunks were provided to ground the answer."],
                summary="Cannot verify grounding without retrieved chunks.",
            )

        payload = _format_audit_payload(response.query, response.answer, chunks)

        try:
            raw_json = self._call_verifier(payload)
            data = _parse_json_response(raw_json)
        except Exception as exc:
            # Deterministic fallback if LLM audit call fails
            grounded_fallback = len(invalid_indices) == 0 and len(cited_indices) > 0
            return HallucinationReport(
                is_grounded=grounded_fallback,
                confidence=0.5 if grounded_fallback else 0.2,
                recommended_action="pass" if grounded_fallback else "revise",
                cited_indices=cited_indices,
                invalid_citation_indices=invalid_indices,
                citation_issues=[f"Verifier fallback used due to error: {exc}"],
                summary="Heuristic citation check completed (LLM audit unavailable).",
            )

        llm_issues = [str(x) for x in data.get("citation_issues", []) if x]
        if invalid_indices:
            llm_issues.append(
                f"Out-of-range inline citations found: {invalid_indices} (valid range: 1..{valid_max_idx})."
            )

        unsupported = [str(x) for x in data.get("unsupported_claims", []) if x]
        contradictions = [str(x) for x in data.get("contradictions", []) if x]

        raw_conf = data.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            confidence = 0.5

        if invalid_indices:
            confidence = min(confidence, 0.3)

        is_grounded = bool(data.get("is_grounded", False)) and not invalid_indices and not unsupported
        action = str(data.get("recommended_action", "revise")).lower()
        if action not in {"pass", "revise", "abstain"}:
            action = "pass" if is_grounded else "revise"

        return HallucinationReport(
            is_grounded=is_grounded,
            confidence=confidence,
            recommended_action=action,
            cited_indices=cited_indices,
            invalid_citation_indices=invalid_indices,
            unsupported_claims=unsupported,
            citation_issues=llm_issues,
            contradictions=contradictions,
            summary=str(data.get("summary", "")).strip(),
        )