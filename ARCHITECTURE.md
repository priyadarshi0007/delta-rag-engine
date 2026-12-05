# Delta RAG Engine - System Architecture

**Version:** 2.0  
**Last Updated:** December 2024  
**Status:** Production

---

## Executive Summary

Delta RAG Engine is a **hybrid retrieval-augmented generation (RAG) system** designed for enterprise document intelligence. It combines semantic search, lexical retrieval, and cross-encoder reranking with built-in hallucination detection and verification to deliver **trustworthy, grounded answers** from indexed documents, presentations, and diagrams.

### Key Capabilities

- **Multi-format ingestion**: PDFs, Markdown, Word documents, PowerPoint, images (OCR + vision)
- **Hybrid retrieval**: Vector + BM25 lexical search fused via Reciprocal Rank Fusion (RRF)
- **Intelligent reranking**: Cross-encoder model for semantic relevance scoring
- **Verification layer**: Automated hallucination detection, citation validation, contradiction checking
- **Self-correction**: One-shot revision loop grounded strictly in source documents
- **Deep research**: Concept extraction, web grounding, and codebase analysis
- **Local-first**: DuckDB + Qdrant for offline-capable, deterministic processing

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│         (Streamlit: Chat, Research, Sync & Index)               │
└────────────────────────┬────────────────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        │                                 │
        ▼                                 ▼
   ┌─────────────┐              ┌──────────────────┐
   │  RAG Chat   │              │ Deep Concept     │
   │  Pipeline   │              │ Research Agent   │
   └──────┬──────┘              └────────┬─────────┘
          │                              │
          ▼                              ▼
   ┌──────────────────────────────────────────────┐
   │      ORCHESTRATION LAYER                     │
   │  • RAGPipeline                               │
   │  • DeepConceptAgent                          │
   │  • Result Aggregation & Caching              │
   └──────────┬───────────────────────────────────┘
              │
        ┌─────┴─────────────────┬──────────────────┬─────────────────┐
        │                       │                  │                 │
        ▼                       ▼                  ▼                 ▼
   ┌─────────────┐    ┌──────────────────┐  ┌──────────────┐  ┌──────────────┐
   │ Retrieval   │    │  Generation      │  │ Verification │  │ Storage      │
   │             │    │                  │  │              │  │              │
   │ • Hybrid    │    │ • GeminiGenerator│  │ • Hallucin.  │  │ • VectorStore│
   │   Retriever │    │   (Draft)        │  │   Detector   │  │   (Qdrant)   │
   │ • RRF Fusion│    │ • Revision Loop  │  │ • Citation   │  │ • CatalogDB  │
   │ • Cross-    │    │   (Grounded)     │  │   Validation │  │   (DuckDB)   │
   │   Encoder   │    │                  │  │ • Abstention │  │              │
   │   Reranking │    │                  │  │   Logic      │  │              │
   └─────────────┘    └──────────────────┘  └──────────────┘  └──────────────┘
        │                                                           ▲
        └───────────────────────────────────────────────────────────┘
                              Retrieval Loop
```

---

## Phase 1: Data Ingestion Pipeline

### Overview
The ingestion pipeline transforms raw documents into indexed, retrievable chunks with embeddings. It follows a strict status lifecycle to track processing state and enable incremental updates.

### Component: Scanner (`src/ingestion/scanner.py`)

**Purpose**: Discovers and catalogs files for processing

**Supported Formats**:
- `.pdf` — PDF documents
- `.md` — Markdown files
- `.txt` — Plain text
- `.docx` — Microsoft Word
- `.pptx` — Microsoft PowerPoint (slides + speaker notes)
- `.png`, `.jpg` — Images (OCR + vision extraction)

**Operations**:
- Scans `data/raw/` recursively
- Computes file hashes (SHA-256) to detect changes
- Creates or updates document records in `CatalogStore`
- Tracks: file path, file name, ingestion timestamp

**Output**: Document records with status `discovered`

### Component: Parser (`src/ingestion/parser.py`)

**Purpose**: Normalizes diverse document formats into structured text blocks

**Key Features**:
- **PDF extraction**: Preserves section headers, page numbers
- **PowerPoint parsing**: Separates slide content from speaker notes; extracts tables and bullet points
- **Vision extraction**: Processes `.png`/`.jpg` via Gemini Vision API for OCR and diagram description
- **Metadata preservation**: Maintains hierarchical section structure (e.g., `Chapter 2 > Section 2.1`)

**Data Structure** (`ParsedBlock`):
```python
@dataclass
class ParsedBlock:
    section_header: str      # Hierarchical path (e.g., "Chapter 1 > Introduction")
    raw_text: str            # Normalized text content
    source_type: str         # "text", "table", "image", "speaker_notes"
    metadata: dict           # Additional context (page, slide number, etc.)
```

**Output**: List of `ParsedBlock` items per document

### Component: Chunker (`src/ingestion/chunker.py`)

**Purpose**: Splits large blocks into manageable chunks with semantic overlap

**Algorithm**:
- **Sliding window** over token sequences (using `tiktoken` for accurate counts)
- **Configurable parameters**:
  - `chunk_size_tokens`: 500 (default)
  - `overlap_tokens`: 100 (default, enables semantic continuity)
- **Token estimation**: Tracks approximate token count for each chunk

**Data Structure** (`ChunkRecord`):
```python
@dataclass
class ChunkRecord:
    chunk_id: str            # Unique identifier (UUID)
    doc_id: str              # Parent document
    chunk_index: int         # Position in document
    section_header: str      # Inherited from block
    raw_text: str            # Chunk text
    token_estimate: int      # Approximate token count
```

**Output**: Chunk records persisted to `CatalogStore` with status `chunked`

### Component: Embedder (`src/ingestion/embedder.py`)

**Purpose**: Converts text to dense vector representations for semantic search

**Model**: `gemini-embedding-001` (768-dimensional)

**Operations**:
- **Batch processing**: Processes chunks in batches (default: 32 per request) for efficiency
- **Query encoding**: Supports both document and query embedding via `embed_documents()` and `embed_query()`

**Configuration**:
```yaml
embedding_model: "gemini-embedding-001"
embedding_dimensions: 768
batch_size: 32
```

**Output**: Vector embeddings stored in `VectorStore`

### Component: Indexer (`src/ingestion/run_index.py`)

**Purpose**: Orchestrates embedding pipeline and upserts to vector store

**Workflow**:
1. Retrieves documents with status `chunked`
2. Formats chunks for embedding (prepends file name + section header)
3. Calls `GeminiEmbedder` in batches
4. Creates `VectorChunkInput` items with:
   - Vector embedding
   - Chunk text and metadata payload
   - Chunk ID and document link
5. Upserts to Qdrant collection
6. Updates document status to `indexed`

**Entry Point**: `index_chunked_documents(batch_size=32)`

---

## Phase 2: Retrieval & Reranking

### Overview
Retrieval combines dense and sparse search signals, fuses rankings, and applies learned relevance scoring to identify the most relevant chunks.

### Component: Hybrid Retriever (`src/retrieval/hybrid_retriever.py`)

**Purpose**: Combines vector and lexical search via Reciprocal Rank Fusion (RRF)

**Algorithm**:

1. **Vector Retrieval** (Semantic Signal)
   - Encodes query via `GeminiEmbedder.embed_query()`
   - Performs HNSW search in Qdrant
   - Returns `top_candidate_k` results with similarity scores

2. **BM25 Lexical Retrieval** (Keyword Signal)
   - Tokenizes query
   - Performs TF-IDF search in DuckDB
   - Returns `top_candidate_k` results with BM25 scores

3. **Reciprocal Rank Fusion (RRF)**
   - Combines rankings using formula: `score(doc) = Σ 1/(k + rank)`
   - Deduplicates by chunk ID while preserving rank order
   - Produces fused ranking of `candidate_k` chunks (default: 25)

4. **Cross-Encoder Reranking**
   - Re-scores top `candidate_k` chunks using cross-encoder model
   - Reranker: `ms-marco-MiniLM-L-6-v2`
   - Returns top-K reranked chunks (default: 5)

**Configuration**:
```yaml
candidate_k: 25           # Candidate pool for reranking
top_k: 5                  # Final top-K chunks
rrf_k: 60                 # RRF hyperparameter
reranker_model: "ms-marco-MiniLM-L-6-v2"
```

**Output**: Sorted list of `RetrievedChunk` with text, metadata, and relevance scores

### Component: Cross-Encoder Reranker (`src/retrieval/cross_encoder_reranker.py`)

**Purpose**: Applies learned relevance scoring to query-chunk pairs

**Model**: `ms-marco-MiniLM-L-6-v2`
- Lightweight, optimized for latency
- Trained on MS MARCO relevance judgments
- Scores range: 0–1 (1 = most relevant)

**Input**: Query string and list of candidate chunks

**Output**: Sorted chunks by relevance score

---

## Phase 3: Answer Generation & Verification

### Overview
Generates grounded, in-context answers with built-in hallucination detection and optional revision.

### Component: Generator (`src/generation/generator.py`)

**Purpose**: Produces draft answers grounded in retrieved chunks

**Model**: `gemini-3.5-flash-lite` (configurable via `settings.llm_model`)

**Prompt Strategy**:
- Provides query and top-K chunks as context
- Requests inline citations (e.g., `[Source: filename.pdf, section 2.1]`)
- Instructs model to decline answering if evidence is insufficient

**Output**: `RAGResponse` with answer text and citation metadata

### Component: Hallucination Detector (`src/agents/hallucination_detector.py`)

**Purpose**: Audits generated answers for factual alignment with source chunks

**Checks**:

| Check | Purpose |
|-------|---------|
| **Unsupported Claims** | Identifies statements not grounded in retrieved chunks |
| **Citation Issues** | Verifies inline citations reference actual chunk content |
| **Contradictions** | Detects conflicts between answer and source material |
| **Consistency** | Checks for internal logical inconsistencies |

**Output**: `HallucinationReport` with:
- **Status**: `PASS` (trustworthy) / `FLAG` (minor issues) / `FAIL` (unreliable)
- **Recommended Action**: `accept` / `revise` / `abstain`
- **Summary**: Human-readable explanation
- **Issues**: Detailed list of detected problems

### Component: RAG Pipeline (`src/generation/pipeline.py`)

**Purpose**: Orchestrates retrieval, generation, and verification

**Workflow**:

```
1. Retrieve chunks
   └─ Call HybridRetriever.retrieve(query, limit=top_k, candidate_k=candidate_k)

2. Generate draft
   └─ Call Generator.generate(query, chunks)

3. Verify & decide
   └─ Call HallucinationDetector.verify(draft, chunks)
   ├─ If status == PASS or FLAG with accept → Return draft
   ├─ If action == revise && allow_revision → Go to step 4
   └─ If action == abstain → Return safe abstention

4. Revision (optional)
   ├─ Format feedback from audit report
   ├─ Re-generate with grounding instruction: 
   │  "Fix these issues using ONLY the provided sources: [feedback]"
   ├─ Re-verify
   └─ Return revised answer with was_revised=True

5. Return VerifiedRAGResult
   └─ response (answer + citation)
   └─ report (audit result)
   └─ chunks (retrieved sources)
   └─ was_revised (flag)
```

**Entry Point**: `pipeline.ask(query, limit=5, candidate_k=25, allow_revision=True)`

**Output**: `VerifiedRAGResult` with answer, audit report, and source chunks

---

## Phase 4: Deep Concept Research (Optional)

### Overview
Extracts key concepts from a topic, grounds them in local RAG chunks (optional), and enriches with web sources and codebase analysis.

### Component: Deep Concept Agent (`src/agents/concept_research_agent.py`)

**Purpose**: Performs comprehensive topic research with multiple grounding strategies

**Workflow**:

1. **Local Context Building** (Optional)
   - If `use_local_rag=True`, queries RAG system for topic-related chunks
   - Accumulates chunk text as local grounding context
   - Used to inform concept extraction

2. **Concept Extraction**
   - Prompts LLM to extract N concepts (default: 3)
   - Generates search queries per concept
   - Output: `Concept(name, description, why_it_matters, search_queries)`

3. **Web Article Search**
   - Uses Gemini's Google Search integration
   - Searches for each concept
   - Retrieves top articles with URLs

4. **Article Summarization**
   - Fetches and summarizes top articles per concept
   - Links concept to article
   - Output: `Article(title, url, concept, summary, why_read)`

5. **Code Analysis**
   - Scans `src/` directory via AST parsing
   - Extracts class definitions and summaries
   - Finds classes relevant to research topic via LLM matching
   - Output: `ClassSummary(class_name, file_path, role, key_methods, summary)`

**Entry Point**: `agent.run(topic, local_context, code_dir, max_concepts=3)`

**Output**: `DeepResearchReport` with concepts, articles, and class summaries

---

## Storage Layer

### Component: Vector Store (Qdrant)

**Purpose**: Stores and retrieves dense vector embeddings

**Configuration**:
```yaml
path: "storage/qdrant_local/"
collection_name: "delta_rag_chunks"
vector_size: 768
vector_distance: "cosine"
```

**Collection Schema**:
- **ID**: Chunk ID (UUID)
- **Vector**: 768-dimensional embedding
- **Payload**: Metadata
  - `chunk_id`, `doc_id`, `file_name`
  - `section_header`, `chunk_index`
  - `raw_text`, `token_estimate`

**Operations**:
- `upsert_chunks(items)`: Batch insert/update chunks with vectors
- `search(query_vector, top_k)`: HNSW nearest-neighbor search

### Component: Catalog Store (DuckDB)

**Purpose**: Tracks document/chunk lifecycle and enables lexical search

**Schema**:

#### `documents` Table
```sql
CREATE TABLE documents (
  doc_id TEXT PRIMARY KEY,
  rel_file_path TEXT,
  file_name TEXT,
  status TEXT,  -- discovered, chunked, indexed, failed
  error_message TEXT,
  ingestion_timestamp DATETIME
);
```

#### `chunks` Table
```sql
CREATE TABLE chunks (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT,
  chunk_index INTEGER,
  section_header TEXT,
  raw_text TEXT,
  token_estimate INTEGER,
  FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
);
```

**Operations**:
- Track document status lifecycle
- BM25 lexical search over chunk text + metadata
- Retrieve chunks by document or status
- Summary statistics (counts by status)

---

## Configuration

**File**: `src/config.py` or `.env`

**Key Settings**:
```yaml
# Paths
project_root: "."
data_raw_dir: "data/raw"
duckdb_path: "storage/catalog.duckdb"
qdrant_path: "storage/qdrant_local"

# Embedding
embedding_model: "gemini-embedding-001"
embedding_dimensions: 768

# Chunking
chunk_size_tokens: 500
chunk_overlap_tokens: 100

# Retrieval
candidate_k: 25           # Candidate pool for reranking
top_k: 5                  # Final top-K chunks
rrf_k: 60                 # RRF hyperparameter

# Generation & Verification
llm_model: "gemini-3.5-flash-lite"
allow_revision: true      # Enable one-shot revision loop

# Qdrant
qdrant_collection: "delta_rag_chunks"
qdrant_host: "localhost"  # For remote Qdrant (optional)
qdrant_port: 6333         # For remote Qdrant (optional)
```

---

## User Interface

**Framework**: Streamlit

### Tab 1: 💬 RAG Chat
- **Input**: User question
- **Process**: `pipeline.ask()`
- **Output**:
  - Final answer (with inline citations)
  - Audit metrics (status, confidence, revision flag)
  - Retrieved source chunks (expandable list)
  - Processing time

**Features**:
- Session-based message history
- Result caching to avoid redundant queries
- Interactive chunk inspection

### Tab 2: 🔬 Deep Concept Research
- **Input**: Research topic
- **Options**:
  - Ground with local RAG chunks (checkbox)
  - Max concepts to extract (slider: 1–6)
- **Output**:
  - Extracted concepts with descriptions and search queries
  - Recommended web articles with summaries
  - Relevant `src/` classes with roles and methods

**Features**:
- Research-specific result caching
- Code-to-research linking

### Sidebar Controls
- **Top-K slider**: 2–12 chunks (default: 5)
- **Candidate pool slider**: 10–50 (default: 25)
- **Auto-revision checkbox**: Enable one-shot grounding-based revision
- **Sync & Index button**: Triggers `ingest_all()` → `index_chunked_documents()`
- **Catalog status**: Document/chunk counts by lifecycle status

---

## Data Flow Diagram (ASCII)

```
User Input (Question or Topic)
         │
         ├──────────────────────────────────┬──────────────────────┐
         │                                  │                      │
         ▼                                  ▼                      ▼
    RAG Chat                           Research Agent           Sidebar
    └─ Query                           └─ Topic                 └─ Config
         │                                 │                        │
         ▼                                 ▼                        ▼
    Retriever                         Concept Extractor         (Sync/Index)
    ├─ Vector Search                  ├─ Local Context Build        │
    ├─ BM25 Search                    ├─ Concept Extract             │
    └─ RRF + Rerank                   ├─ Web Search              run_scan()
         │                             ├─ Article Summarize      parse_document()
         ▼                             └─ Code Analysis          chunk_blocks()
    Top-K Chunks                           │                    embedder.embed()
         │                                 ▼                     VectorStore.upsert()
         ▼                             Research Report            CatalogStore.save()
    Generator                              │
    ├─ Format Context                      ▼
    └─ Call LLM                        Render Report
         │                             (Concepts, Articles,
         ▼                              Classes)
    Draft Answer
         │
         ▼
    HallucinationDetector
    ├─ Audit Claims
    ├─ Validate Citations
    └─ Check Contradictions
         │
         ├─ PASS ─────────────────────────┐
         │                                │
         ├─ FLAG (Revise) ─────┐           │
         │                    │           │
         └─ FAIL (Abstain) ───┼─┐         │
                              │ │         │
                              ▼ ▼         ▼
                           Revise or   Return
                           Abstain    Result
                              │         │
                              └─────────┤
                                      ▼
                            VerifiedRAGResult
                            (Answer + Report)
                                      │
                                      ▼
                            Render in Streamlit
                            ├─ Answer text
                            ├─ Audit metrics
                            └─ Source chunks
```

---

## Performance Considerations

### Latency Optimization
- **Vector search**: HNSW in Qdrant (~50–100ms for 1M vectors)
- **BM25 search**: DuckDB TF-IDF (~10–50ms)
- **RRF fusion**: O(candidate_k log candidate_k) (~5ms)
- **Cross-encoder reranking**: Lightweight model (~100–200ms for 25 chunks)
- **LLM generation**: 1–3s (depends on context length and model)
- **Verification**: 1–2s (LLM-based auditing)

**Total typical latency**: 3–8 seconds end-to-end (cached: <100ms)

### Scalability
- **DuckDB**: Handles 10M+ chunks efficiently
- **Qdrant**: Supports 100M+ vectors with HNSW indexing
- **Batch processing**: Embedder processes documents in configurable batches
- **Session caching**: Reduces redundant computations

---

## Security & Data Privacy

- **Local-first**: All data stored locally (DuckDB + Qdrant)
- **API credentials**: Managed via environment variables (`.env`)
- **No logging**: Query/document text not logged to external systems
- **Input validation**: Sanitized file paths and query inputs

---

## Development & Contribution

### Project Structure
```
delta-rag-engine/
├── app.py                      # Streamlit UI entry point
├── src/
│   ├── config.py              # Configuration & settings
│   ├── ingestion/
│   │   ├── scanner.py         # File discovery
│   │   ├── parser.py          # Format normalization
│   │   ├── chunker.py         # Text chunking
│   │   ├── embedder.py        # Vector encoding
│   │   ├── run_ingest.py      # Orchestration
│   │   ├── run_index.py       # Indexing orchestration
│   │   └── adapters.py        # Format-specific handlers
│   ├── retrieval/
│   │   ├── hybrid_retriever.py # Vector + BM25 + RRF
│   │   ├── cross_encoder_reranker.py # Relevance reranking
│   │   ├── vector_retriever.py     # Qdrant interface
│   │   └── types.py           # Data structures
│   ├── generation/
│   │   ├── generator.py       # LLM-based generation
│   │   ├── pipeline.py        # End-to-end RAG orchestration
│   │   └── types.py           # Response data structures
│   ├── agents/
│   │   ├── concept_research_agent.py  # Deep research
│   │   └── hallucination_detector.py  # Answer verification
│   └── storage/
│       ├── vector_store.py    # Qdrant client
│       ├── catalog.py         # DuckDB catalog
│       └── types.py           # Payload schemas
├── data/
│   └── raw/                   # Input documents
├── storage/
│   ├── catalog.duckdb         # Document & chunk metadata
│   └── qdrant_local/          # Vector embeddings
└── requirements.txt
```

### Testing & Quality
- Unit tests: Core retrieval and generation logic
- Integration tests: End-to-end ingestion and RAG pipeline
- Manual verification: Audit report accuracy and revision effectiveness

---

## Troubleshooting

### Issue: "Can't automatically merge"
**Solution**: Rebase feature branch on latest main
```bash
git fetch origin
git rebase origin/main
git push origin <branch> --force
```

### Issue: Large files in git history
**Solution**: Use `git filter-branch` to remove
```bash
git filter-branch --force --index-filter 'git rm --cached --ignore-unmatch <file>' -- <branch>
```

### Issue: Vector search returns irrelevant results
**Diagnosis**:
- Check `candidate_k` and `top_k` values
- Verify chunks are properly indexed (check `catalog_duckdb` status)
- Inspect embedding quality (compare query vs. chunk vectors)
**Solution**: Increase `candidate_k`, lower RRF threshold, or tune cross-encoder confidence

### Issue: Hallucination detector too strict/lenient
**Tuning**:
- Adjust LLM temperature in `generator.py`
- Modify audit criteria in `hallucination_detector.py`
- Review sample `HallucinationReport` outputs to calibrate threshold

---

## References

- **Reciprocal Rank Fusion**: Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning methods" (2009)
- **Cross-Encoders**: Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models" (2021)
- **Qdrant Documentation**: https://qdrant.tech/documentation/
- **DuckDB Documentation**: https://duckdb.org/docs/
- **Gemini API**: https://ai.google.dev/

---

**For questions or contributions, please open an issue or submit a pull request.**
