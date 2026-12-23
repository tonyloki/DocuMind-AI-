# DocuMind AI

**Intelligent Multi-Document Knowledge Assistant**

DocuMind AI is a Retrieval-Augmented Generation (RAG) application that enables users to upload multiple documents, ask natural-language questions, retrieve relevant information using semantic and keyword search, and receive context-grounded answers with source citations.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41%2B-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.x-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20API-F55036)
![Hugging Face](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-FFD21E?logo=huggingface&logoColor=black)

---

## Project Overview

**DocuMind AI** is a local-first web application for querying collections of PDF documents in plain English. It combines dense semantic embeddings, sparse BM25 lexical matching, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, persistent vector storage, conversational memory, and Groq-hosted LLM inference behind a clean Streamlit interface.

- **Why it was developed:** To provide a modular, verifiable, and transparent RAG system where every answer can be traced back to the exact document and page that supported it.
- **Problem it solves:** Eliminates manual keyword hunting across lengthy PDFs and reduces unsupported LLM hallucinations through grounded context retrieval and score-based abstention.
- **How RAG is used:** Rather than asking an LLM to answer from memory, DocuMind AI retrieves and reranks the most relevant document passages at query time and injects them—labeled with source and page tags—directly into the generation prompt.
- **Who benefits:** Students, researchers, engineers, policy analysts, and technical teams who need fast, cited question answering across internal handbooks, specifications, and reference PDFs.

---

## Problem Statement

Working with multiple lengthy PDF documents creates three recurring challenges:

1. **Fragmented information:** Critical facts, metrics, and requirements are spread across many files and pages, making manual reading slow and error-prone.
2. **Vocabulary mismatch:** Pure keyword search misses paraphrased concepts, while pure vector search can miss exact identifiers, acronyms, or SLA numbers.
3. **Lack of trustworthiness:** General-purpose chatbots often generate fluent but ungrounded answers without indicating which document or page supports each claim—or fail to decline when a question lies outside the documents.

---

## Key Features

Every feature below is classified strictly by verified repository status.

### Implemented
- **Multiple PDF document uploads** with magic-header validation (`%PDF`), non-empty checks, size limit (50 MB), and safe filename sanitization.
- **PDF text extraction & metadata preservation** (`source`, 1-indexed `page`, `total_pages`, `doc_id`, SHA-256 `doc_hash`, `ingested_at`, optional PDF `title`/`author`).
- **Duplicate document handling** using SHA-256 content hashes and filenames (**Skip duplicates** or **Replace existing**).
- **Configurable text chunking & overlap** via `RecursiveCharacterTextSplitter` with strict bounds checking and deterministic `chunk_id` generation.
- **Hugging Face embedding generation** using `sentence-transformers/all-MiniLM-L6-v2` (normalized CPU vectors, cached across reruns).
- **Persistent ChromaDB vector storage** (`chroma_db/`) with document inventory, per-document deletion, and full collection reset.
- **Semantic similarity retrieval** (cosine similarity normalized to `[0, 1]`).
- **BM25 keyword retrieval** (`rank-bm25` `BM25Okapi` with stopword filtering and alphanumeric tokenization).
- **Hybrid retrieval** combining semantic and BM25 candidates via **Reciprocal Rank Fusion (RRF, `k=60`)**.
- **Cross-Encoder reranking** using `cross-encoder/ms-marco-MiniLM-L6-v2` to jointly score `(query, chunk)` pairs.
- **Groq LLM integration** (`openai/gpt-oss-120b` default; `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` selectable) using `GROQ_API_KEY` from the environment.
- **Conversational memory & follow-up rewriting** via `CONDENSE_QUESTION_PROMPT` and recent turn history passed into `RAG_PROMPT`.
- **Source citations** showing document filename and 1-indexed page number inline (`[Source: file.pdf, p.X]`) and as UI citation pills.
- **Retrieved context & scoring inspector** displaying Semantic, BM25, RRF, and Cross-Encoder scores side-by-side (usable offline without an API key).
- **Graceful irrelevant-question handling** combining a configurable minimum relevance threshold with strict abstention instructions.
- **Retrieval evaluation suite** computing `HitRate@N`, `Precision@N`, `Recall@N`, `MRR`, keyword coverage, and abstention rate against `data/eval_dataset.json`.
---

## Technology Stack

| Technology | Version / Model | Role in DocuMind AI |
| --- | --- | --- |
| **Python** | `3.12+` | Core application runtime |
| **Streamlit** | `>=1.41.0,<2.0.0` | Interactive web UI, sidebar controls, chat interface, and caching |
| **LangChain** | `0.3.27` (`core`, `community`, `chroma`, `groq`, `huggingface`, `text-splitters`) | Document abstraction, text splitting, prompts, and LLM/vector-store adapters |
| **ChromaDB** | `>=0.6.3` | Persistent local vector database storing normalized chunk embeddings and metadata |
| **Hugging Face Sentence Transformers** | `>=5.0.0,<6.0.0` (`all-MiniLM-L6-v2`) | Dense semantic embedding generation |
| **Groq API** | `langchain-groq==0.3.7` (`openai/gpt-oss-120b` default) | Low-latency contextual answer generation and follow-up rewriting |
| **BM25 (`rank-bm25`)** | `>=0.2.2` (`BM25Okapi`) | Sparse lexical keyword retrieval |
| **Cross-Encoder** | `cross-encoder/ms-marco-MiniLM-L6-v2` | Joint `(query, passage)` relevance reranking and abstention scoring |
| **PyPDF (`pypdf`)** | `>=5.0.0` | Page-by-page PDF text and metadata extraction |

Additional supporting libraries used in the repository: `python-dotenv` (`.env` loading), `pandas` (UI tables), `fpdf2` (synthetic sample PDF generator), and `pytest` (automated tests).

---

## System Architecture

### Document Ingestion Pipeline

`Document Upload → Text Extraction → Chunking → Embeddings → ChromaDB Storage`

### Question-Answering Pipeline

`User Question → Query Processing → Hybrid Retrieval → Reranking → Context Construction → Groq LLM → Grounded Answer + Citations`

```mermaid
flowchart TB
    subgraph Ingestion ["Document Ingestion Pipeline"]
        A[Multiple PDF Uploads] --> B[Validation & SHA-256 Hash\nloaders/pdf_loader.py]
        B --> C[Page Text Extraction\nPyPDF + 1-Indexed Metadata]
        C --> D[Text Chunking & Overlap\nservices/chunker.py]
        D --> E[Hugging Face Embeddings\nall-MiniLM-L6-v2]
        E --> F[(Persistent ChromaDB\nchroma_db/)]
    end

    subgraph QA ["Question-Answering Pipeline"]
        Q[User Question + Chat History] --> R[Query Processing / Follow-up Rewrite\nCONDENSE_QUESTION_PROMPT]
        R --> H1[Semantic Search\nChromaDB Cosine]
        R --> H2[Keyword Search\nBM25Okapi]
        F --> H1
        F --> H2
        H1 --> M[Hybrid Retrieval\nReciprocal Rank Fusion]
        H2 --> M
        M --> X[Cross-Encoder Reranking\nms-marco-MiniLM-L6-v2]
        X --> G{Relevance Threshold}
        G -- Below Threshold --> AB[Graceful Abstention\nNo Unsupported Claim]
        G -- Relevant --> CXT[Context Construction\nInline Source & Page Tags]
        CXT --> L[Groq LLM\nservices/llm.py]
        L --> OUT[Grounded Answer + Citations]
    end
```

---

## RAG Workflow

1. **Document Ingestion:** Users upload one or more PDF files (or load the built-in synthetic sample PDFs). Each file is validated for `.pdf` extension, non-empty content, maximum size (50 MB), and `%PDF` magic bytes.
2. **Text Extraction:** `PDFLoader` extracts text per page using `PyPDFLoader` (`pypdf`), computes a SHA-256 hash (`doc_hash`), skips blank pages, and attaches 1-indexed page numbers and file metadata.
3. **Text Chunking:** `Chunker` divides pages into overlapping segments using `RecursiveCharacterTextSplitter` with configurable `chunk_size` and `chunk_overlap`, assigning deterministic `chunk_id` values.
4. **Embedding Generation:** `EmbeddingModel` encodes each chunk into a normalized 384-dimensional vector using `sentence-transformers/all-MiniLM-L6-v2` on CPU (cached per process).
5. **Vector Indexing:** `VectorDB` persists chunks and embeddings to ChromaDB (`chroma_db/`), enforcing duplicate handling via SHA-256 hash and filename checks (**Skip duplicates** or **Replace existing**).
6. **Semantic and Keyword Retrieval:** At query time, ChromaDB retrieves the top semantic candidates by cosine similarity while `BM25Retriever` retrieves exact/lexical matches over the persisted chunk corpus.
7. **Hybrid Retrieval:** In `hybrid` mode, ranked lists from semantic search and BM25 are merged using **Reciprocal Rank Fusion** ($\sum \frac{1}{60 + \text{rank}}$) without domain-specific heuristics.
8. **Reranking:** When enabled, `Reranker` scores every `(query, chunk)` candidate jointly with `cross-encoder/ms-marco-MiniLM-L6-v2` and selects the top-N highest-scoring passages.
9. **Context-Aware Generation:** If conversation history exists, `CONDENSE_QUESTION_PROMPT` rewrites follow-ups into standalone retrieval queries. A relevance guard checks whether the top score meets the configured threshold before calling Groq (`openai/gpt-oss-120b` by default) with `RAG_PROMPT`.
10. **Source Citation:** Retrieved passages are tagged with `[Source: filename.pdf, p.X]`; answers cite those tags inline, and the UI displays deduplicated citation pills alongside a full **Sources & Context** scoring table.

---

## Project Structure

```text
.
├── app.py                        # Streamlit web interface (5 tabs + sidebar config)
├── config.py                     # Environment loading, model names & defaults
├── requirements.txt              # Verified Python dependencies
├── pytest.ini                    # Pytest discovery settings
├── .env.example                  # Environment variable template
├── .gitignore                    # Excludes .env, .venv, chroma_db/, uploads/
├── ATTRIBUTION.md                # Upstream attribution & adaptation summary
├── IMPLEMENTATION_REPORT.md      # Audit findings, verification & test report
├── README.md                     # Project documentation
├── loaders/
│   ├── __init__.py
│   └── pdf_loader.py             # PDF validation, SHA-256 hashing & extraction
├── services/
│   ├── __init__.py
│   ├── chunker.py                # Configurable text chunking & chunk metadata
│   ├── embeddings.py             # Cached Hugging Face embeddings wrapper
│   ├── vector_db.py              # Persistent ChromaDB CRUD & deduplication
│   ├── bm25_store.py             # BM25Okapi keyword retriever
│   ├── reranker.py               # Cross-Encoder reranking service
│   ├── llm.py                    # Groq ChatGroq factory & key validation
│   ├── rag.py                    # Hybrid RRF, memory, citations & abstention
│   └── evaluation.py             # Labelled QA IR evaluation metrics
├── prompts/
│   ├── __init__.py
│   └── prompt.py                 # RAG_PROMPT & CONDENSE_QUESTION_PROMPT
├── utils/
│   ├── __init__.py
│   └── logging_utils.py          # Structured stderr logging & secret redaction
├── data/
│   ├── sample_docs/
│   │   ├── ai_governance_policy.pdf
│   │   ├── cloud_security_architecture.pdf
│   │   └── product_engineering_handbook.pdf
│   ├── eval_dataset.json         # 13 labelled QA items (10 answerable, 3 irrelevant)
│   └── eval_results.json         # Latest benchmark output
├── scripts/
│   ├── generate_sample_docs.py   # Regenerates synthetic PDFs & eval dataset
│   └── evaluate_retrieval.py     # CLI benchmark across 4 retrieval pipelines
└── tests/
    ├── conftest.py               # Shared synthetic PDF & ChromaDB fixtures
    ├── test_ingestion.py
    ├── test_chunking.py
    ├── test_vector_db.py
    ├── test_retrieval.py
    ├── test_rag_generation.py
    └── test_eval_dataset.py
```

---

## Installation and Setup

### Prerequisites
- Python **3.12** (recommended) or **3.13**
- A Groq API key from https://console.groq.com/ (required only for live LLM answer generation; uploading, indexing, retrieval, reranking, and evaluation run offline).

### 1. Clone the Repository

```bash
git clone https://github.com/tonyloki/DocuMind-AI-.git documind-ai
cd documind-ai
```

### 2. Create a Python Virtual Environment

```bash
python -m venv .venv
```

*(Or with `uv`: `uv venv --python 3.12 .venv`.)*

### 3. Activate the Virtual Environment

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Or with `uv`: `uv pip install -r requirements.txt`.)*

### 5. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and set your `GROQ_API_KEY` (see [Environment Variables](#environment-variables)).

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (default: `http://localhost:8501`). The first cold startup imports `torch` and loads the two local Hugging Face models (`all-MiniLM-L6-v2` and `ms-marco-MiniLM-L6-v2`).

---

## Environment Variables

A ready-to-copy template is provided in [.env.example](.env.example).

| Variable | Example / Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | `your_groq_api_key` | Required for Groq answer generation and follow-up rewriting |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Default Groq model (must be enabled on your Groq account) |
| `GROQ_TEMPERATURE` | `0.0` | LLM sampling temperature (`0.0`–`2.0`) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face sentence embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-Encoder reranking model |
| `CHROMA_DB_DIR` | `chroma_db` | Directory for persistent ChromaDB storage |
| `CHROMA_COLLECTION_NAME` | `documind_chunks` | ChromaDB collection name |
| `DEFAULT_CHUNK_SIZE` | `800` | Default chunk length (characters) |
| `DEFAULT_CHUNK_OVERLAP` | `150` | Default overlap between chunks (characters) |
| `DEFAULT_TOP_K` | `8` | Candidate pool retrieved per search leg |
| `DEFAULT_RERANK_TOP_N` | `4` | Final passages passed to the LLM |
| `DEFAULT_MIN_RELEVANCE_SCORE` | `-3.5` | Minimum Cross-Encoder score before abstaining |
| `MAX_MEMORY_TURNS` | `6` | Maximum recent turn pairs retained in prompt history |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |

Never commit `.env` or hardcode API keys in source files.

---

## Usage Instructions

1. **Launch the application** with `streamlit run app.py` and confirm sidebar status (`Groq API ready` when configured).
2. **Upload documents** in the **Documents** tab (select multiple PDFs, or click **Load Built-in Synthetic Sample PDFs** to populate the demo corpus).
3. **Index documents** by choosing **Skip duplicates** or **Replace existing**, then clicking **Index Uploaded PDFs**. Progress indicators report per-file status and SHA-256 deduplication counts.
4. **Ask questions** in the **Chat** tab. Adjust `Retrieval Mode` (`hybrid`, `semantic`, `bm25`), `Candidate Pool (Top-K)`, `Final Context Chunks (Top-N)`, `Cross-Encoder Reranking`, and `Filter by Document` in the sidebar at any time.
5. **Understand generated answers:** Factual claims include inline citations like `[Source: cloud_security_architecture.pdf, p.2]`, summarized as pill badges beneath each response. Off-topic questions trigger a clear abstention warning.
6. **Inspect source references** in the **Sources & Context** tab to review every retrieved chunk's text, `chunk_id`, matched retrieval source(s), Semantic score, BM25 score, RRF score, and Cross-Encoder logit.

---

## Example Questions

Using the bundled synthetic PDFs in `data/sample_docs/`:

- **Direct document question:** *"What are the RPO and RTO disaster recovery targets?"*
- **Multi-document question:** *"How do the encryption/retention requirements in the AI governance policy and cloud security architecture work together?"*
- **Follow-up question (memory):**
  1. *"What is the Severity 1 incident acknowledgement SLA?"*
  2. *"And what about the post-incident review deadline for it?"*
- **Semantic retrieval question:** *"How long before automated systems shut down stale cloud credentials?"* (matches *"45 days"* IAM access key policy even without exact wording)
- **Out-of-context / irrelevant question:** *"What is the recipe for baking a classic sourdough pizza crust?"* (triggers relevance guard and abstains gracefully)

---

## Evaluation and Testing

### Automated Test Suite

Run all unit and integration tests:

```bash
python -m pytest tests -v
```

Test modules verify PDF extraction/metadata, upload validation, chunking bounds, embedding dimensions, ChromaDB persistence/deduplication/deletion, semantic/BM25/hybrid/reranking retrieval, conversational follow-up rewriting, citation extraction, irrelevant-question abstention, missing-key error handling, and labelled dataset evaluation.

### Retrieval Evaluation Benchmark

Run the CLI benchmark comparing all four pipelines against `data/eval_dataset.json` (10 answerable + 3 irrelevant queries across 3 synthetic PDFs / 10 chunks):

```bash
python scripts/evaluate_retrieval.py
```

### Metrics Explained
- **HitRate@N:** Fraction of answerable queries where the expected `(source, page)` appears in the top-N retrieved chunks.
- **Precision@N:** Average fraction of the top-N returned chunks that belong to the expected `(source, page)`.
- **Recall@N:** Fraction of expected ground-truth pages recovered in the top-N results.
- **Mean Reciprocal Rank (MRR):** Average of `1 / rank` of the first relevant chunk (higher means relevant context ranks closer to `#1`).
- **Keyword Coverage:** Average fraction of expected answer keywords present across the top-N retrieved text.
- **Abstention Rate:** Fraction of irrelevant/unanswerable queries correctly declined by the relevance threshold guard.
- **Answer Faithfulness:** Currently enforced through strict grounding prompts, inline citations, and abstention rules; automated quantitative faithfulness scoring is planned (not yet implemented).

### Latest Executed Benchmark Output

*(Recorded from `python scripts/evaluate_retrieval.py` on the current repository state — `top_k=8`, `top_n=4`:)*

| Pipeline | Hit@4 | Precision@4 | Recall@4 | MRR | Keyword Coverage | Abstention Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Semantic (no rerank) | 90.00% | 0.300 | 90.00% | 0.900 | 90.00% | 100.00% |
| BM25 (no rerank) | 100.00% | 0.575 | 100.00% | 1.000 | 100.00% | 100.00% |
| Hybrid RRF (no rerank) | 100.00% | 0.350 | 100.00% | 0.950 | 100.00% | 100.00% |
| **Hybrid RRF + Cross-Encoder** | **100.00%** | **0.325** | **100.00%** | **1.000** | **100.00%** | **100.00%** |

---

## Limitations

- **Text-based PDFs only:** Scanned or image-only PDFs fail text extraction with a clear error message because OCR is not implemented.
- **CPU startup latency:** Cold startup loads `torch`, `all-MiniLM-L6-v2`, and `ms-marco-MiniLM-L6-v2` (~15–30 seconds on CPU; cached thereafter).
- **Small synthetic evaluation set:** `data/eval_dataset.json` contains 13 queries across 3 short two-page PDFs; Precision@4 is structurally capped because each answerable query maps to a single target page while 4 chunks are returned.
- **External API requirement for generation:** Uploading, indexing, retrieval, reranking, and evaluation run offline, but answer generation and LLM follow-up rewriting require a valid `GROQ_API_KEY` and account access to the selected Groq model.
- **No automated faithfulness judge:** Generated prose is not automatically checked sentence-by-sentence against retrieved chunks.
- **Windows ChromaDB temp locks:** Temporary ChromaDB directories can stay file-locked until process exit on Windows (`scripts/evaluate_retrieval.py` sets `ignore_cleanup_errors=True`).

---

## Future Improvements *(Planned)*

- Additional document formats (`.docx`, `.txt`, `.csv`, `.pptx`) with per-format metadata.
- Better PDF parsing for complex tables, headers/footers, and OCR for scanned documents.
- Automated citation validation and answer-faithfulness scoring (e.g., NLI/entailment checks).
- Side-by-side multi-document comparison workflows.
- Larger, multi-domain retrieval evaluation benchmarks with per-page and cross-document questions.
- Streaming LLM responses and improved chat export options in the Streamlit UI.

---
