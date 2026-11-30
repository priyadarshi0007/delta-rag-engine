# System Architecture

```mermaid
flowchart TD
    %% ==========================================
    %% OFFLINE / INGESTION & INDEXING PIPELINE
    %% ==========================================
    subgraph INGEST ["1. Ingestion & Dual-Store Indexing (Offline / Batch)"]
        direction LR
        SRC["Source Corpus\n(PDFs & Markdown\ne.g. h41.pdf, IMF 2026,\nshort_runbook.md, delta_01..15.md)"]
        CHK["Section-Aware Chunker\n(file_name, section_header,\nchunk_index, raw_text)"]
        EMB["Embedding Model\ngemini-embedding-001\n(768-dim dense vectors)"]
        QDR[("Qdrant Vector Store\nstorage/qdrant\nCollection: delta_rag_chunks\nMetric: Cosine")]
        DDB[("DuckDB Catalog\nstorage/catalog.duckdb\nTables: documents, chunks")]

        SRC --> CHK
        CHK --> EMB --> QDR
        CHK --> DDB
    end

    %% ==========================================
    %% QUERY-TIME EXECUTION PIPELINE
    %% ==========================================
    subgraph QUERY ["2. Query-Time Pipeline (src/cli.py)"]
        direction TB
        USR(["User Query via CLI\npython -m src.cli [flags] 'query'"])

        subgraph RET ["Retrieval Layer (src/retrieval/)"]
            direction LR
            VEC["VectorRetriever\nEmbed query -> Qdrant top-K\n-> Hydrate text/meta from\nDuckDB (read_only=True)"]
            BM25["BM25 Lexical Ranker\nTokenized corpus from DuckDB\n(TF saturation k1, len norm b)"]
            RRF["Reciprocal Rank Fusion (RRF)\nscore = sum(1 / (k + rank))\nk=60, candidate_k > limit\nDedupe by chunk_id"]
            CHUNKS["RetrievedChunk[]\n(unique chunk_id, score, sources)"]

            VEC --> RRF
            BM25 --> RRF
            RRF --> CHUNKS
        end

        subgraph GEN ["Generation Layer (src/generation/)"]
            direction LR
            CTX["Context Formatter\nBuilds numbered [Source N]\nblocks + metadata"]
            LLM["GeminiGenerator\nPrimary: gemini-3.5-flash\nFallback: gemini-3.7-flash\ntemp=0.2, retry + backoff"]
            RESP["RAGResponse\n(query, answer, model,\ncitations[])"]

            CTX --> LLM --> RESP
        end

        subgraph VER ["Phase 1 Agent Verification (src/agents/)"]
            direction LR
            HDA["HallucinationDetector\n- Regex [N] index bounds check\n- JSON grounding & contradiction\n  audit (temp=0.0)\n- Confidence [0.0..1.0] &\n  recommended_action"]
            STRICT{"--strict-grounding\n& action == 'abstain'?"}
            ABS["Replace answer with\nverified abstention notice"]

            HDA --> STRICT
            STRICT -- "Yes" --> ABS
            STRICT -- "No / Pass" --> OUT
        end

        OUT(["Final CLI Output\nFormatted Text or --json\n(Answer, Citations,\nOptional Verification & Context)"])

        USR --> VEC
        USR --> BM25
        CHUNKS --> CTX
        RESP --> HDA
        ABS --> OUT
    end

    %% ==========================================
    %% EVALUATION HARNESS
    %% ==========================================
    subgraph EVAL ["3. Evaluation Suite (src/eval/)"]
        direction LR
        DS["EvalCase Dataset\nAnswerable + Out-of-Scope\nabstention cases"]
        RUN["runner.py\nVector vs. Hybrid\n--with-generation"]
        MET["metrics.py\nFile Hit@k, MRR,\nKeyword Recall,\nCitation & Abstention checks"]
        REP[("storage/eval_report.json")]

        DS --> RUN --> MET --> REP
    end

    DDB -. "Read-only hydration\n& BM25 corpus" .-> RET
    QDR -. "ANN vector search" .-> VEC
    RET -. "Benchmarked by" .-> EVAL
    GEN -. "Evaluated when\n--with-generation" .-> EVAL
```
