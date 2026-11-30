from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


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


def parse_document(file_path: Path) -> Iterator[ParsedBlock]:
    """Dispatches a supported file to its streaming parser."""
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        yield from parse_pdf(file_path)
    elif suffix in TEXT_SUFFIXES:
        yield from parse_markdown_or_text(file_path)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}' for {file_path.name}")