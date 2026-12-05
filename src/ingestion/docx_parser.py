from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any

from docx import Document
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


TIMESTAMP_RE = re.compile(r"^\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*$")
SPEAKER_TURN_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z .'@_-]{1,48}[A-Za-z.])\s*:\s*(.+)$"
)
SESSION_HEADER_RE = re.compile(
    r"^(Session\s+\d+)\s*-\s*(\d{4}_\d{2}_\d{2})", re.IGNORECASE
)

BOILERPLATE_PREFIXES = (
    "you should review gemini's notes",
    "how is the quality of these specific notes",
    "please rate the new quick notes tab",
    "want to see more? view the full notes",
    "transcription ended after",
    "this editable transcript was computer generated",
)

NON_SPEAKER_PREFIXES = (
    "http://",
    "https://",
    "note",
    "summary",
    "details",
    "next steps",
    "transcript",
    "what it does",
    "what it stores",
)


@dataclass
class ParsedChunk:
    chunk_id: str
    doc_id: str
    file_name: str
    doc_type: str
    section_type: str
    section_header: str
    chunk_index: int
    raw_text: str
    chunk_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Normalize whitespace and line endings consistently before hashing/embedding."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()

def _normalize_speaker(name: str) -> str:
    """Normalize speaker casing and whitespace so duplicate-cased names merge cleanly."""
    cleaned = " ".join(name.strip().split())
    if not cleaned:
        return cleaned
    parts: list[str] = []
    for token in cleaned.split(" "):
        # Preserve all-caps initials/acronyms like "AI" or "J.R."
        if len(token) <= 4 and token.isupper():
            parts.append(token)
        else:
            parts.append(token.capitalize())
    return " ".join(parts)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_boilerplate(line: str) -> bool:
    low = line.strip().lower()
    return any(low.startswith(prefix) for prefix in BOILERPLATE_PREFIXES)


def _is_valid_speaker(name: str) -> bool:
    cleaned = name.strip()
    if not cleaned or len(cleaned) > 50:
        return False
    if TIMESTAMP_RE.match(cleaned):
        return False
    # Must contain at least two letters and must not look like a numbered outline item or timestamp
    if sum(ch.isalpha() for ch in cleaned) < 2:
        return False
    low = cleaned.lower()
    if any(low.startswith(prefix) for prefix in NON_SPEAKER_PREFIXES):
        return False
    return True


def _table_to_markdown(table: Table) -> str:
    rows_out: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows_out.append("| " + " | ".join(cells) + " |")
    if len(rows_out) >= 2:
        col_count = len(table.columns)
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        return "\n".join([rows_out[0], sep, *rows_out[1:]])
    return "\n".join(rows_out)


def _split_block(text: str, max_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Split a long text block along turn/line/sentence boundaries with overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            split_at = max(
                text.rfind("\n", start + max_chars // 2, end),
                text.rfind(". ", start + max_chars // 2, end),
            )
            if split_at != -1:
                end = split_at + (1 if text[split_at] == "." else 0)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return parts


def _classify_major_section(line: str) -> tuple[str, str] | None:
    """Detect major transcript/notes bands and return (section_type, canonical_header)."""
    low = line.strip().lower()
    if low == "summary":
        return ("summary", "Summary")
    if low == "next steps":
        return ("next_steps", "Next steps")
    if low == "details":
        return ("details", "Details")
    if low.endswith(" - transcript") or low == "transcript":
        return ("transcript", line.strip())
    return None


def parse_docx_transcript(
    path: str | Path,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ParsedChunk]:
    """Parse .docx meeting transcripts (including Gemini notes + transcripts) and structured docs."""
    file_path = Path(path)
    doc = Document(str(file_path))
    doc_id = file_path.stem
    file_name = file_path.name

    session_match = SESSION_HEADER_RE.search(file_name)
    session_label = session_match.group(1) if session_match else None
    session_date = session_match.group(2) if session_match else None

    major_type = "body"
    major_header = "General"
    sub_header: str | None = None

    pending_timestamp: str | None = None
    current_timestamp: str | None = None
    current_speaker: str | None = None
    buf: list[str] = []

    # Records: (section_type, section_header, speaker, timestamp, content)
    segments: list[tuple[str, str, str | None, str | None, str]] = []

    def active_header() -> str:
        if sub_header and sub_header != major_header:
            return f"{major_header} > {sub_header}"
        return major_header

    def flush_buf() -> None:
        nonlocal buf
        if not buf:
            return
        combined = normalize_text("\n".join(buf))
        buf = []
        if combined:
            segments.append(
                (major_type, active_header(), current_speaker, current_timestamp, combined)
            )

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = normalize_text(para.text)
            if not text or _is_boilerplate(text):
                continue

            # 1. Standalone timestamp line (e.g., "00:28:20")
            ts_match = TIMESTAMP_RE.match(text)
            if ts_match:
                flush_buf()
                pending_timestamp = ts_match.group(1)
                current_timestamp = pending_timestamp
                continue

            # 2. Major transcript/notes section headers
            major_hit = _classify_major_section(text)
            if major_hit is not None:
                flush_buf()
                major_type, major_header = major_hit
                sub_header = None
                pending_timestamp = None
                current_timestamp = None
                current_speaker = None
                continue

            # 3. Word Heading styles
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                flush_buf()
                if major_type == "body":
                    major_header = text
                    sub_header = None
                else:
                    sub_header = text
                current_speaker = None
                continue

            # 4. Speaker turn ("Speaker Name: utterance")
            speaker_match = SPEAKER_TURN_RE.match(text)
            if speaker_match:
                candidate_speaker = speaker_match.group(1).strip()
                if _is_valid_speaker(candidate_speaker):
                    flush_buf()
                    current_speaker = _normalize_speaker(candidate_speaker)
                    if pending_timestamp:
                        current_timestamp = pending_timestamp
                        pending_timestamp = None
                    buf.append(text)
                    continue

            if pending_timestamp:
                current_timestamp = pending_timestamp
                pending_timestamp = None

            buf.append(text)

        elif isinstance(child, CT_Tbl):
            flush_buf()
            table = Table(child, doc)
            md_table = normalize_text(_table_to_markdown(table))
            if md_table:
                segments.append(
                    (major_type, active_header(), current_speaker, current_timestamp, md_table)
                )

    flush_buf()

    chunks: list[ParsedChunk] = []
    chunk_idx = 0

    for sec_type, sec_header, speaker, timestamp, content in segments:
        for piece in _split_block(content, max_chars=max_chunk_chars, overlap_chars=overlap_chars):
            meta_bits = [file_name, sec_header]
            if timestamp:
                meta_bits.append(f"t={timestamp}")
            if speaker:
                meta_bits.append(f"speaker={speaker}")

            enriched_text = f"[{' | '.join(meta_bits)}]\n{piece}"
            c_hash = sha256_text(enriched_text)
            chunk_id = f"{doc_id}::chunk_{chunk_idx:04d}"

            chunks.append(
                ParsedChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    file_name=file_name,
                    doc_type="docx",
                    section_type=sec_type,
                    section_header=sec_header,
                    chunk_index=chunk_idx,
                    raw_text=enriched_text,
                    chunk_hash=c_hash,
                    metadata={
                        "doc_id": doc_id,
                        "file_name": file_name,
                        "doc_type": "docx",
                        "section_type": sec_type,
                        "section_header": sec_header,
                        "speaker": speaker,
                        "timestamp": timestamp,
                        "session": session_label,
                        "session_date": session_date,
                        "chunk_index": chunk_idx,
                        "chunk_hash": c_hash,
                    },
                )
            )
            chunk_idx += 1

    return chunks
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


TIMESTAMP_RE = re.compile(r"^\s*(\d{2}:\d{2}:\d{2})\s*$")
SPEAKER_TURN_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 .'@_-]{1,50}?)\s*:\s*(.*)$")
SESSION_HEADER_RE = re.compile(r"^(Session\s+\d+)\s*-\s*(\d{4}_\d{2}_\d{2})", re.IGNORECASE)

BOILERPLATE_PREFIXES = (
    "you should review gemini's notes",
    "how is the quality of these specific notes",
    "please rate the new quick notes tab",
    "want to see more? view the full notes",
    "transcription ended after",
    "this editable transcript was computer generated",
)


@dataclass
class ParsedChunk:
    chunk_id: str
    doc_id: str
    file_name: str
    doc_type: str
    section_type: str
    section_header: str
    chunk_index: int
    raw_text: str
    chunk_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Normalize whitespace and line endings consistently before hashing/embedding."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_boilerplate(line: str) -> bool:
    low = line.strip().lower()
    return any(low.startswith(prefix) for prefix in BOILERPLATE_PREFIXES)


def _table_to_markdown(table: Table) -> str:
    rows_out: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows_out.append("| " + " | ".join(cells) + " |")
    if len(rows_out) >= 2:
        col_count = len(table.columns)
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        return "\n".join([rows_out[0], sep, *rows_out[1:]])
    return "\n".join(rows_out)


def _split_block(text: str, max_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Split a long text block along turn/line/sentence boundaries with overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            split_at = max(
                text.rfind("\n", start + max_chars // 2, end),
                text.rfind(". ", start + max_chars // 2, end),
            )
            if split_at != -1:
                end = split_at + (1 if text[split_at] == "." else 0)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return parts


def _classify_major_section(line: str) -> tuple[str, str] | None:
    """Detect major transcript/notes bands and return (section_type, canonical_header)."""
    low = line.strip().lower()
    if low == "summary":
        return ("summary", "Summary")
    if low == "next steps":
        return ("next_steps", "Next steps")
    if low == "details":
        return ("details", "Details")
    if low.endswith(" - transcript") or low == "transcript":
        return ("transcript", line.strip())
    return None


def parse_docx_transcript(
    path: str | Path,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ParsedChunk]:
    """Parse .docx meeting transcripts (including Gemini notes + transcripts) and structured docs."""
    file_path = Path(path)
    doc = Document(str(file_path))
    doc_id = file_path.stem
    file_name = file_path.name

    session_match = SESSION_HEADER_RE.search(file_name)
    session_label = session_match.group(1) if session_match else None
    session_date = session_match.group(2) if session_match else None

    major_type = "body"
    major_header = "General"
    sub_header: str | None = None

    pending_timestamp: str | None = None
    current_timestamp: str | None = None
    current_speaker: str | None = None
    buf: list[str] = []

    # Records: (section_type, section_header, speaker, timestamp, content)
    segments: list[tuple[str, str, str | None, str | None, str]] = []

    def active_header() -> str:
        if sub_header and sub_header != major_header:
            return f"{major_header} > {sub_header}"
        return major_header

    def flush_buf() -> None:
        nonlocal buf
        if not buf:
            return
        combined = normalize_text("\n".join(buf))
        buf = []
        if combined:
            segments.append(
                (major_type, active_header(), current_speaker, current_timestamp, combined)
            )

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = normalize_text(para.text)
            if not text or _is_boilerplate(text):
                continue

            # Check for major Gemini transcript section headers
            major_hit = _classify_major_section(text)
            if major_hit is not None:
                flush_buf()
                major_type, major_header = major_hit
                sub_header = None
                pending_timestamp = None
                current_timestamp = None
                current_speaker = None
                continue

            # Check standalone timestamp line (e.g., "00:28:20" in Gemini transcripts)
            ts_match = TIMESTAMP_RE.match(text)
            if ts_match:
                flush_buf()
                pending_timestamp = ts_match.group(1)
                continue

            # Check Word Heading styles
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                flush_buf()
                if major_type == "body":
                    major_header = text
                    sub_header = None
                else:
                    sub_header = text
                current_speaker = None
                continue

            # Check speaker turn ("Speaker Name: utterance")
            speaker_match = SPEAKER_TURN_RE.match(text)
            if speaker_match and major_type in {"transcript", "body"}:
                candidate_speaker = speaker_match.group(1).strip()
                # Avoid treating URLs or short labels like "Note" as speakers unless in transcript
                if not candidate_speaker.lower().startswith(("http", "https")):
                    flush_buf()
                    current_speaker = candidate_speaker
                    current_timestamp = pending_timestamp or current_timestamp
                    pending_timestamp = None
                    buf.append(text)
                    continue

            if pending_timestamp and major_type == "transcript":
                current_timestamp = pending_timestamp
                pending_timestamp = None

            buf.append(text)

        elif isinstance(child, CT_Tbl):
            flush_buf()
            table = Table(child, doc)
            md_table = normalize_text(_table_to_markdown(table))
            if md_table:
                segments.append(
                    (major_type, active_header(), current_speaker, current_timestamp, md_table)
                )

    flush_buf()

    chunks: list[ParsedChunk] = []
    chunk_idx = 0

    for sec_type, sec_header, speaker, timestamp, content in segments:
        for piece in _split_block(content, max_chars=max_chunk_chars, overlap_chars=overlap_chars):
            meta_bits = [file_name, sec_header]
            if timestamp:
                meta_bits.append(f"t={timestamp}")
            if speaker:
                meta_bits.append(f"speaker={speaker}")

            enriched_text = f"[{' | '.join(meta_bits)}]\n{piece}"
            c_hash = sha256_text(enriched_text)
            chunk_id = f"{doc_id}::chunk_{chunk_idx:04d}"

            chunks.append(
                ParsedChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    file_name=file_name,
                    doc_type="docx",
                    section_type=sec_type,
                    section_header=sec_header,
                    chunk_index=chunk_idx,
                    raw_text=enriched_text,
                    chunk_hash=c_hash,
                    metadata={
                        "doc_id": doc_id,
                        "file_name": file_name,
                        "doc_type": "docx",
                        "section_type": sec_type,
                        "section_header": sec_header,
                        "speaker": speaker,
                        "timestamp": timestamp,
                        "session": session_label,
                        "session_date": session_date,
                        "chunk_index": chunk_idx,
                        "chunk_hash": c_hash,
                    },
                )
            )
            chunk_idx += 1

    return chunks