# data/raw/

This folder contains raw input documents for ingestion into the Delta RAG Engine.

## Supported Formats

- **PDF** (`.pdf`) — Documents, reports, research papers
- **Word** (`.docx`, `.doc`) — Structured documents, notes
- **Markdown** (`.md`) — Markdown documentation
- **Text** (`.txt`) — Plain text files
- **PowerPoint** (`.pptx`) — Slides and speaker notes
- **Images** (`.png`, `.jpg`) — Diagrams, screenshots (OCR + vision extraction)

## Usage

1. Add your documents to this folder
2. Run the ingestion pipeline via the Streamlit UI:
   - **Sidebar → "Sync & Index `data/raw`"**
   - Or run: `python -m src.ingestion.run_ingest`
3. Documents will be parsed, chunked, embedded, and indexed

## Notes

- This folder is **gitignored** — local documents won't be committed to the repository
- Supports incremental updates — only new/modified documents are reprocessed
- Large files (>100MB) are supported
- Directory structure is preserved in chunk metadata

## Example

```
data/raw/
├── company_handbook.pdf
├── meeting_notes.docx
├── architecture.md
├── diagram.png
└── research_paper.pdf
```
