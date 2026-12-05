from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import settings


class ExtractedConcept(BaseModel):
    name: str
    why_it_matters: str
    search_queries: list[str] = Field(default_factory=list)


class ConceptBundle(BaseModel):
    topic: str
    concepts: list[ExtractedConcept]


class ArticleRecommendation(BaseModel):
    concept: str
    title: str
    url: str
    why_read: str
    summary: str


class ClassSummary(BaseModel):
    class_name: str
    file_path: str
    role: str
    key_methods: list[str]
    summary: str


class DeepResearchReport(BaseModel):
    topic: str
    concepts: list[ExtractedConcept]
    articles: list[ArticleRecommendation]
    class_summaries: list[ClassSummary]


def build_local_context(
    pipeline: Any,
    topic: str,
    limit: int = 6,
    candidate_k: int = 24,
) -> str:
    """Pulls formatted local RAG chunks for a topic to ground concept extraction."""
    retriever = getattr(pipeline, "retriever", None)
    if retriever is None or not hasattr(retriever, "retrieve"):
        return ""

    chunks = retriever.retrieve(topic, limit=limit, candidate_k=candidate_k)
    if not chunks:
        return ""

    parts: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        file_name = (
            getattr(ch, "file_name", None)
            or (ch.get("file_name") if isinstance(ch, dict) else "unknown")
        )
        section = (
            getattr(ch, "section_header", None)
            or (ch.get("section_header") if isinstance(ch, dict) else "")
        )
        text = (
            getattr(ch, "raw_text", None)
            or (ch.get("raw_text") if isinstance(ch, dict) else "")
        )
        parts.append(f"[{idx}] ({file_name} | {section}) {text}")

    return "\n\n".join(parts)


class ConceptExtractor:
    """Extracts core concepts and search queries from a topic and optional local RAG context."""

    def __init__(self, client: genai.Client, model: str | None = None) -> None:
        self.client = client
        self.model = model or getattr(settings, "llm_model", "gemini-3.5-flash-lite")

    def extract(
        self,
        topic: str,
        local_context: str = "",
        max_concepts: int = 4,
    ) -> ConceptBundle:
        prompt = f"""
You are a technical research & learning planner.
Extract up to {max_concepts} key concepts for the topic below, ordered from foundational to practical/advanced.
For each concept, provide:
- name: concise concept name
- why_it_matters: 1-2 sentences explaining why it matters
- search_queries: 2 focused search queries to find high-signal technical articles or docs

Topic: {topic}

Local context from indexed notes/slides/diagrams:
{local_context[:4000] if local_context else "None"}
""".strip()

        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": ConceptBundle,
            },
        )
        return ConceptBundle.model_validate_json(resp.text)


class WebArticleSearcher:
    """Searches the live web via Gemini Google Search grounding and returns article hits."""

    def __init__(self, client: genai.Client, model: str | None = None) -> None:
        self.client = client
        self.model = model or getattr(settings, "llm_model", "gemini-3.5-flash-lite")

    def search(self, query: str, max_results: int = 4) -> list[dict[str, str]]:
        prompt = (
            f"Find authoritative technical articles, engineering blog posts, or documentation for: {query}. "
            "Summarize the key technical insights from the top sources."
        )
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
            ),
        )

        hits: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            metadata = getattr(candidates[0], "grounding_metadata", None)
            chunks = getattr(metadata, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                url = getattr(web, "uri", None) or ""
                title = getattr(web, "title", None) or "Web Source"
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    hits.append(
                        {
                            "title": title,
                            "url": url,
                            "content": (resp.text or "")[:2000],
                        }
                    )
                if len(hits) >= max_results:
                    break

        return hits


class ArticleSummarizer:
    """Selects and summarizes top articles per concept into structured recommendations."""

    def __init__(self, client: genai.Client, model: str | None = None) -> None:
        self.client = client
        self.model = model or getattr(settings, "llm_model", "gemini-3.5-flash-lite")

    def summarize_results(
        self,
        concept_name: str,
        search_hits: list[dict[str, str]],
        max_articles_per_concept: int = 2,
    ) -> list[ArticleRecommendation]:
        if not search_hits:
            return []

        formatted_hits = "\n\n".join(
            f"Title: {h.get('title', 'Untitled')}\nURL: {h.get('url', '')}\nNotes: {h.get('content', '')[:1500]}"
            for h in search_hits[:6]
        )

        prompt = f"""
Select up to {max_articles_per_concept} distinct, high-value articles for the concept "{concept_name}".
Only use URLs present in the sources below—do not invent URLs.
Return:
- concept: "{concept_name}"
- title: clean article/site title
- url: exact URL from the sources
- why_read: 1 sentence explaining what the reader will learn
- summary: 3-4 concise sentences summarizing the core takeaways

Sources:
{formatted_hits}
""".strip()

        class _ArticleList(BaseModel):
            items: list[ArticleRecommendation]

        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": _ArticleList,
            },
        )
        return _ArticleList.model_validate_json(resp.text).items


class CodeClassSummarizer:
    """Inspects Python files in a directory and summarizes relevant classes using AST + LLM."""

    def __init__(self, client: genai.Client, model: str | None = None) -> None:
        self.client = client
        self.model = model or getattr(settings, "llm_model", "gemini-3.5-flash-lite")

    @staticmethod
    def extract_class_asts(root_dir: str | Path, max_files: int = 30) -> list[dict[str, str]]:
        root = Path(root_dir)
        extracted: list[dict[str, str]] = []
        if not root.exists():
            return extracted

        py_files = sorted(root.rglob("*.py"))[:max_files]
        for path in py_files:
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except Exception:
                continue

            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [
                        n.name
                        for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    docstring = ast.get_docstring(node) or ""
                    extracted.append(
                        {
                            "class_name": node.name,
                            "file_path": str(path),
                            "methods": ", ".join(methods[:12]),
                            "docstring": docstring[:500],
                        }
                    )
        return extracted

    def summarize_relevant_classes(
        self,
        topic: str,
        concepts: list[ExtractedConcept],
        code_dir: str | Path = "src",
        max_classes: int = 6,
    ) -> list[ClassSummary]:
        classes_meta = self.extract_class_asts(code_dir)
        if not classes_meta:
            return []

        concept_names = ", ".join(c.name for c in concepts)
        catalog_text = "\n".join(
            f"- {c['class_name']} ({c['file_path']}): methods=[{c['methods']}] | doc={c['docstring']}"
            for c in classes_meta
        )

        prompt = f"""
Given the research topic "{topic}" and concepts [{concept_names}], pick up to {max_classes} classes from the list below that are most relevant and summarize each one clearly.
Only return classes that appear in the available classes list below.
For each class, return:
- class_name
- file_path
- role: concise responsibility
- key_methods: list of important method names
- summary: 2-3 sentences explaining what the class does and how it fits in

Available classes:
{catalog_text[:8000]}
""".strip()

        class _ClassList(BaseModel):
            items: list[ClassSummary]

        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": _ClassList,
            },
        )
        return _ClassList.model_validate_json(resp.text).items


class DeepConceptAgent:
    """Orchestrates concept extraction, web search, article summarization, and class summarization."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        resolved_model = model or getattr(settings, "llm_model", "gemini-3.5-flash-lite")
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.extractor = ConceptExtractor(client=client, model=resolved_model)
        self.searcher = WebArticleSearcher(client=client, model=resolved_model)
        self.summarizer = ArticleSummarizer(client=client, model=resolved_model)
        self.class_summarizer = CodeClassSummarizer(client=client, model=resolved_model)

    def run(
        self,
        topic: str,
        local_context: str = "",
        code_dir: str | Path = "src",
        max_concepts: int = 3,
        max_articles_per_concept: int = 2,
    ) -> DeepResearchReport:
        bundle = self.extractor.extract(
            topic=topic,
            local_context=local_context,
            max_concepts=max_concepts,
        )

        articles: list[ArticleRecommendation] = []
        seen_urls: set[str] = set()
        for concept in bundle.concepts:
            hits: list[dict[str, str]] = []
            for q in concept.search_queries[:1]:
                hits.extend(self.searcher.search(q))
            for art in self.summarizer.summarize_results(
                concept.name,
                hits,
                max_articles_per_concept=max_articles_per_concept,
            ):
                if art.url not in seen_urls:
                    seen_urls.add(art.url)
                    articles.append(art)

        class_summaries = self.class_summarizer.summarize_relevant_classes(
            topic=topic,
            concepts=bundle.concepts,
            code_dir=code_dir,
        )

        return DeepResearchReport(
            topic=topic,
            concepts=bundle.concepts,
            articles=articles,
            class_summaries=class_summaries,
        )