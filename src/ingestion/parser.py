from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from google import genai
from google.genai import types
from pptx import Presentation
from pypdf import PdfReader

from src.config import settings
from src.ingestion.docx_parser import parse_docx_transcript

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ParsedBlock:
    section_header: str
    text: str
    page_number: int | None = None


def parse_markdown_or_text(file_path: Path) -> Iterator[ParsedBlock]:
    """Streams logical sections split by Markdown '#' headings."""
    current_header = file_path.stem
    buffer: list[str] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("#"):
                content = "\n".join(buffer).strip()
                if content:
                    yield ParsedBlock(
                        section_header=current_header,
                        text=content,
                        page_number=None,
                    )
                heading_text = stripped.lstrip("#").strip()
                current_header = heading_text or file_path.stem
                buffer = []
            else:
                buffer.append(line.rstrip("\n"))

    tail = "\n".join(buffer).strip()
    if tail:
        yield ParsedBlock(
            section_header=current_header,
            text=tail,
            page_number=None,
        )


def parse_pdf(file_path: Path) -> Iterator[ParsedBlock]:
    """Streams non-empty PDF pages one at a time using pypdf."""
    reader = PdfReader(str(file_path))
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            yield ParsedBlock(
                section_header=f"Page {page_num}",
                text=extracted,
                page_number=page_num,
            )


def _extract_docx_section(item: object, fallback_index: int) -> str:
    metadata = getattr(item, "metadata", None)
    if isinstance(metadata, dict):
        for key in ("section_header", "section_type", "speaker"):
            val = metadata.get(key)
            if val:
                return str(val)
    for attr in ("section_header", "section_type", "speaker"):
        val = getattr(item, attr, None)
        if val:
            return str(val)
    return f"Section {fallback_index}"


def parse_docx(file_path: Path) -> Iterator[ParsedBlock]:
    """Streams parsed .docx transcript/document items into ParsedBlock records."""
    for idx, item in enumerate(parse_docx_transcript(file_path), start=1):
        raw_text = (
            getattr(item, "raw_text", None)
            or getattr(item, "text", None)
            or ""
        ).strip()
        if not raw_text:
            continue
        yield ParsedBlock(
            section_header=_extract_docx_section(item, idx),
            text=raw_text,
            page_number=None,
        )


def parse_pptx(file_path: Path) -> Iterator[ParsedBlock]:
    """Streams slide text, tables, and speaker notes from a .pptx deck as ParsedBlock items."""
    prs = Presentation(str(file_path))
    for slide_num, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        title = (
            slide.shapes.title.text.strip()
            if slide.shapes.title and slide.shapes.title.text
            else ""
        )
        header = f"Slide {slide_num}: {title}" if title else f"Slide {slide_num}"

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            elif shape.has_table:
                for row in shape.table.rows:
                    row_vals = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(row_vals):
                        parts.append(" | ".join(row_vals))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        combined = "\n".join(parts).strip()
        if combined:
            yield ParsedBlock(
                section_header=header,
                text=combined,
                page_number=slide_num,
            )


def parse_image(file_path: Path) -> Iterator[ParsedBlock]:
    """Uses Gemini multimodal extraction to turn diagrams/sketches into searchable text."""
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }
    mime_type = mime_map[file_path.suffix.lower()]
    client = genai.Client()
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=[
            types.Part.from_bytes(data=file_path.read_bytes(), mime_type=mime_type),
            (
                "Extract all text, labels, tables, flow arrows, and key concepts from this "
                "image into clear structured text for technical documentation search."
            ),
        ],
    )
    extracted = (response.text or "").strip()
    if extracted:
        yield ParsedBlock(
            section_header=f"Image: {file_path.stem}",
            text=extracted,
            page_number=None,
        )


def parse_document(file_path: Path) -> Iterator[ParsedBlock]:
    """Dispatches a supported file to its streaming parser."""
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        yield from parse_pdf(file_path)
    elif suffix in TEXT_SUFFIXES:
        yield from parse_markdown_or_text(file_path)
    elif suffix == ".docx":
        yield from parse_docx(file_path)
    elif suffix == ".pptx":
        yield from parse_pptx(file_path)
    elif suffix in IMAGE_SUFFIXES:
        yield from parse_image(file_path)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}' for {file_path.name}")