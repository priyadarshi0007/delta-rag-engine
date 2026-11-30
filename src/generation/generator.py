import time
from typing import Sequence

from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.generation.types import Citation, RAGResponse
from src.retrieval.types import RetrievedChunk

DEFAULT_SYSTEM_INSTRUCTION = """You are a precise research assistant for delta-rag-engine.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. Rely strictly on facts present in the context chunks; do not guess or bring in outside facts.
2. Cite sources inline using bracketed numbers like [1], [2] matching the context blocks.
3. If the provided context does not contain enough information to answer confidently, state clearly what is missing rather than fabricating an answer.
4. Keep responses concise, accurate, and well-structured."""


def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {idx}]\n"
            f"File: {chunk.file_name} | Section: {chunk.section_header} | Chunk: {chunk.chunk_index}\n"
            f"Content:\n{chunk.raw_text}"
        )
    return "\n\n---\n\n".join(blocks)


class GeminiGenerator:
    """Generates grounded answers from RetrievedChunk items using Gemini."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash",
        temperature: float = 0.2,
        max_retries: int = 4,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.system_instruction = system_instruction
        self.client = genai.Client()

    def _call_with_retry(self, prompt: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            temperature=self.temperature,
        )

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                return response.text or ""
            except APIError as exc:
                if attempt == self.max_retries:
                    raise
                sleep_seconds = float(2 ** attempt)
                print(
                    f"[WARN] Gemini generate attempt {attempt + 1} failed (code={exc.code}); "
                    f"retrying in {sleep_seconds:.1f}s..."
                )
                time.sleep(sleep_seconds)

        raise RuntimeError("Unreachable retry loop exit")

    def generate(self, query: str, chunks: Sequence[RetrievedChunk]) -> RAGResponse:
        """Synthesizes an answer for `query` grounded in `chunks`."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        citations = [
            Citation(
                source_index=idx,
                chunk_id=c.chunk_id,
                file_name=c.file_name,
                section_header=c.section_header,
                chunk_index=c.chunk_index,
                score=c.score,
            )
            for idx, c in enumerate(chunks, start=1)
        ]

        if not chunks:
            return RAGResponse(
                query=query,
                answer="I could not find any relevant context chunks to answer this question.",
                model=self.model,
                citations=[],
            )

        context_text = _format_context(chunks)
        prompt = f"Context:\n{context_text}\n\nQuestion:\n{query}"
        answer_text = self._call_with_retry(prompt).strip()

        return RAGResponse(
            query=query,
            answer=answer_text,
            model=self.model,
            citations=citations,
        )