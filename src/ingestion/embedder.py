import re
import time
from typing import Sequence

from google import genai
from google.genai import types
from google.genai.errors import APIError


def _parse_retry_delay_seconds(error_text: str, default: float = 50.0) -> float:
    """Extracts retryDelay (e.g., '49s' or '41.5s') from Gemini 429 error messages."""
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)s", error_text)
    if match:
        return float(match.group(1)) + 2.0
    return default


class GeminiEmbedder:
    """Batch text embedder backed by the Gemini API with rate-limit-aware retries."""

    # def __init__(
    #     self,
    #     model: str = "gemini-embedding-001",
    #     output_dimensionality: int = 768,
    #     batch_size: int = 12,
    #     max_retries: int = 5,
    #     inter_batch_sleep: float = 1.5,
    # ) -> None:
    #     self.model = model
    #     self.output_dimensionality = output_dimensionality
    #     self.batch_size = batch_size
    #     self.max_retries = max_retries
    #     self.inter_batch_sleep = inter_batch_sleep
    #     self.client = genai.Client()
    
    def __init__(
        self,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 32,
        max_retries: int = 5,
        inter_batch_sleep: float = 0.2,
    ) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.inter_batch_sleep = inter_batch_sleep
        self.client = genai.Client()

    def _embed_batch_with_retry(
        self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        config_kwargs: dict = {"output_dimensionality": self.output_dimensionality}
        if self.model.startswith(("gemini-embedding-001", "gemini-embedding-1.0")):
            config_kwargs["task_type"] = task_type

        config = types.EmbedContentConfig(**config_kwargs)

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                return [list(emb.values) for emb in response.embeddings]
            except APIError as exc:
                if attempt == self.max_retries:
                    raise
                err_str = str(exc)
                if exc.code == 429 or "RESOURCE_EXHAUSTED" in err_str:
                    sleep_seconds = _parse_retry_delay_seconds(err_str, default=50.0)
                else:
                    sleep_seconds = float(2 ** attempt)

                print(
                    f"[WARN] Gemini embed attempt {attempt + 1} failed (code={exc.code}); "
                    f"sleeping {sleep_seconds:.1f}s before retry..."
                )
                time.sleep(sleep_seconds)

        raise RuntimeError("Unreachable retry loop exit")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeds a sequence of document/chunk texts in paced batches."""
        vectors: list[list[float]] = []
        batches = [
            [t for t in texts[start : start + self.batch_size] if t.strip()]
            for start in range(0, len(texts), self.batch_size)
        ]
        non_empty_batches = [b for b in batches if b]

        for idx, batch in enumerate(non_empty_batches):
            vectors.extend(self._embed_batch_with_retry(batch, task_type="RETRIEVAL_DOCUMENT"))
            if self.inter_batch_sleep > 0 and idx < len(non_empty_batches) - 1:
                time.sleep(self.inter_batch_sleep)
        return vectors
    
    def embed_query(self, query: str) -> list[float]:
        """Embeds a single search query string."""
        if not query.strip():
            raise ValueError("Query text cannot be empty.")
        return self.embed_documents([query])[0]