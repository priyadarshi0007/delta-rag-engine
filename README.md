```mermaid
flowchart TD
    subgraph INGEST["1. Ingestion & Dual-Store Indexing"]
        direction LR
        SCN["Scanner (scanner.py)<br/>Walks data/raw (.pdf, .md, .txt, .docx, .pptx, .png/.jpg)<br/>Detects new / modified / unchanged"]
        PRS["Parser (parser.py)<br/>Normalizes into ParsedBlock[]<br/>(pptx slides/tables/notes, vision diagram/OCR text)"]
        CHK["Chunker (chunker.py)<br/>Token-bounded chunks<br/>(file_name, section_header, chunk_index, token_estimate)"]
        EMB["GeminiEmbedder (embedder.py)<br/>gemini-embedding-001 (768-dim dense vectors)<br/>embed_documents / embed_query"]
        IDX["Batch Indexer (run_index.py)<br/>Reads status='chunked', builds VectorChunkInput[]<br/>Upserts to Qdrant & marks 'indexed'"]
        QDR[("Qdrant Vector Store<br/>VectorStore<br/>upsert_chunks / search<br/>Cosine similarity")]
        DDB[("DuckDB Catalog<br/>CatalogStore<br/>Tables: documents, chunks<br/>discovered -> chunked -> indexed")]

        SCN --> PRS --> CHK --> DDB
        CHK --> EMB --> IDX --> QDR
        IDX --> DDB
    end

    subgraph QUERY["2. Query-Time RAG & Verification Pipeline"]
        direction TB
        USR(["User Question via Streamlit UI<br/>app.py (Tab 1: RAG Chat)<br/>session state + query_cache"])

        subgraph RET["Hybrid Retrieval & Reranking"]
            direction LR
            VEC["Dense Vector Search<br/>GeminiEmbedder.embed_query()<br/>-> Qdrant ANN top-K"]
            LEX["Lexical / Keyword Search<br/>DuckDB chunk text & metadata matching"]
            RRF["Reciprocal Rank Fusion (RRF)<br/>Merges dense + lexical ranks<br/>over candidate_k pool"]
            XENC["Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2<br/>Scores (query, chunk) -> top-K"]

            VEC --> RRF
            LEX --> RRF
            RRF --> XENC
        end

        subgraph GEN["Grounded Generation (GeminiGenerator)"]
            direction LR
            CTX["Numbered Context Builder<br/>[1], [2], ... chunks with<br/>file_name & section_header"]
            LLM["Gemini Generator<br/>settings.llm_model (default: gemini-3.5-flash-lite)<br/>Grounded answer + citations"]

            CTX --> LLM
        end

        subgraph VER["Hallucination Audit & Revision"]
            direction LR
            HDA["HallucinationDetector<br/>Verifies claims & [N] citations<br/>against retrieved chunks<br/>Outputs status, confidence, summary"]
            REV{"allow_revision &<br/>audit flagged?"}
            FIX["Auto-Revision Pass<br/>Tightens/revises answer<br/>against source chunks"]

            HDA --> REV
            REV -- "Yes" --> FIX
            REV -- "No / Pass" --> UI_OUT
        end

        UI_OUT(["Streamlit Chat Output<br/>Answer, Audit Metrics,<br/>Audit Summary & Cited Chunks"])

        USR --> VEC
        USR --> LEX
        XENC --> CTX
        LLM --> HDA
        FIX --> UI_OUT
    end

    subgraph AGENT["3. Deep Concept Research Agent"]
        direction LR
        LCTX["Local Context Grounding<br/>build_local_context()<br/>Pulls top chunks from retriever"]
        CEXT["ConceptExtractor<br/>Structured JSON (ConceptBundle)<br/>Extracts concepts + search_queries"]
        WSRC["WebArticleSearcher<br/>Gemini + tools=[{'google_search': {}}]<br/>Extracts grounded web URLs & notes"]
        ASUM["ArticleSummarizer<br/>Structured JSON (ArticleRecommendation[])<br/>Selects & summarizes articles/concept"]
        CSUM["CodeClassSummarizer<br/>Python ast.parse() on src/*.py<br/>+ LLM -> ClassSummary[]"]
        RPT["DeepResearchReport<br/>Rendered in app.py (Tab 2)<br/>with session research_cache"]

        LCTX --> CEXT --> WSRC --> ASUM --> RPT
        CEXT --> CSUM --> RPT
    end

    DDB -. "Chunk catalog & metadata" .-> RET
    QDR -. "Vector search" .-> VEC
    RET -. "Local context grounding" .-> LCTX
    RPT -. "UI tab & cache" .-> USR
```
