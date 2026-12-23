"""DocuMind AI — Intelligent Multi-Document Knowledge Assistant.

Provides a Retrieval-Augmented Generation (RAG) web interface built on
Streamlit, LangChain, persistent ChromaDB, Hugging Face embeddings, BM25
keyword search, Cross-Encoder reranking, and Groq LLM inference.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    CHROMA_COLLECTION_NAME,
    DB_DIRECTORY,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_RELEVANCE_SCORE,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    EVAL_DATASET_PATH,
    GROQ_AVAILABLE_MODELS,
    GROQ_MODEL,
    RERANKER_MODEL,
    RETRIEVAL_MODES,
    SAMPLE_DOCS_DIR,
    UPLOADS_DIR,
    is_groq_configured,
)
from loaders.pdf_loader import PDFLoader
from services.chunker import Chunker
from services.evaluation import evaluate_retriever, load_eval_dataset
from services.rag import HybridRetriever, RAGService
from services.reranker import Reranker
from services.vector_db import VectorDB
from utils.logging_utils import get_logger, sanitize_error_message

logger = get_logger("app")

# ============================================================
# PAGE CONFIG & CLEAN STYLING
# ============================================================

st.set_page_config(
    page_title="DocuMind AI — Intelligent Multi-Document Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .documind-header {
            padding: 1rem 1.25rem;
            border-radius: 0.75rem;
            background: linear-gradient(120deg, #0f172a 0%, #1e293b 65%, #0ea5e9 140%);
            color: #f8fafc;
            margin-bottom: 1rem;
        }
        .documind-header h1 {
            margin: 0;
            font-size: 1.75rem;
            color: #f8fafc;
        }
        .documind-header p {
            margin: 0.25rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .metric-card {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 0.65rem;
            padding: 0.85rem 1rem;
            background: rgba(15, 23, 42, 0.04);
        }
        .citation-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            border-radius: 999px;
            background: rgba(14, 165, 233, 0.14);
            color: #0369a1;
            font-size: 0.82rem;
            font-weight: 500;
            border: 1px solid rgba(14, 165, 233, 0.3);
        }
        .query-badge {
            font-size: 0.82rem;
            color: #475569;
            padding: 0.25rem 0.55rem;
            border-left: 3px solid #0ea5e9;
            background: rgba(14, 165, 233, 0.07);
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CACHED RESOURCES (Persist across reruns)
# ============================================================

@st.cache_resource(show_spinner="Initializing persistent ChromaDB & embedding model...")
def get_vector_db() -> VectorDB:
    return VectorDB(persist_directory=DB_DIRECTORY, collection_name=CHROMA_COLLECTION_NAME)


@st.cache_resource(show_spinner="Loading Cross-Encoder reranker model...")
def get_reranker() -> Reranker:
    return Reranker(model_name=RERANKER_MODEL)


def init_session_state() -> None:
    defaults = {
        "messages": [],
        "last_response": None,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "retrieval_mode": "hybrid",
        "top_k": DEFAULT_TOP_K,
        "rerank_top_n": DEFAULT_RERANK_TOP_N,
        "use_reranker": True,
        "min_relevance_score": DEFAULT_MIN_RELEVANCE_SCORE,
        "source_filter": "All Files",
        "groq_model": GROQ_MODEL,
        "eval_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()
vector_db = get_vector_db()
indexed_docs = vector_db.list_indexed_documents()
source_options = ["All Files"] + [d["source"] for d in indexed_docs]
if st.session_state.source_filter not in source_options:
    st.session_state.source_filter = "All Files"


def build_rag_service() -> RAGService:
    reranker = get_reranker() if st.session_state.use_reranker else None
    return RAGService(vector_db, reranker=reranker, llm_model=st.session_state.groq_model)


# ============================================================
# SIDEBAR: RETRIEVAL CONFIGURATION PANEL
# ============================================================

with st.sidebar:
    st.title("DocuMind AI")
    st.caption("Intelligent Multi-Document Knowledge Assistant")
    st.markdown("---")

    groq_ready = is_groq_configured()
    if groq_ready:
        st.success(f"Groq API ready (`{st.session_state.groq_model}`)")
    else:
        st.warning(
            "GROQ_API_KEY missing. Copy `.env.example` to `.env` to enable live LLM answers. "
            "Upload, indexing, retrieval & reranking work offline."
        )

    st.markdown("### Retrieval Configuration")

    st.session_state.retrieval_mode = st.selectbox(
        "Retrieval Mode",
        options=list(RETRIEVAL_MODES),
        index=list(RETRIEVAL_MODES).index(st.session_state.retrieval_mode),
        help="hybrid = Semantic + BM25 via Reciprocal Rank Fusion (RRF).",
    )

    st.session_state.source_filter = st.selectbox(
        "Filter by Document",
        options=source_options,
        index=source_options.index(st.session_state.source_filter),
    )

    st.session_state.top_k = st.slider(
        "Candidate Pool (Top-K)",
        min_value=1,
        max_value=20,
        value=int(st.session_state.top_k),
        step=1,
    )

    st.session_state.use_reranker = st.toggle(
        "Enable Cross-Encoder Reranking",
        value=bool(st.session_state.use_reranker),
        help=f"Uses {RERANKER_MODEL} to jointly score (query, chunk) pairs.",
    )

    max_rerank_n = int(st.session_state.top_k)
    current_n = min(int(st.session_state.rerank_top_n), max_rerank_n)
    st.session_state.rerank_top_n = st.slider(
        "Final Context Chunks (Top-N)",
        min_value=1,
        max_value=max_rerank_n,
        value=current_n,
        step=1,
    )

    st.session_state.min_relevance_score = st.slider(
        "Min Rerank Relevance Threshold",
        min_value=-10.0,
        max_value=4.0,
        value=float(st.session_state.min_relevance_score),
        step=0.5,
        help="Queries scoring below this threshold are declined to prevent hallucinations.",
    )

    st.markdown("### Chunking Defaults")
    st.session_state.chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=200,
        max_value=2000,
        value=int(st.session_state.chunk_size),
        step=100,
    )
    max_overlap = max(0, int(st.session_state.chunk_size) - 100)
    st.session_state.chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=min(500, max_overlap),
        value=min(int(st.session_state.chunk_overlap), min(500, max_overlap)),
        step=25,
    )

    st.markdown("### Model Settings")
    model_options = list(GROQ_AVAILABLE_MODELS)
    if st.session_state.groq_model not in model_options:
        st.session_state.groq_model = model_options[0]
    st.session_state.groq_model = st.selectbox(
        "Groq LLM Model",
        options=model_options,
        index=model_options.index(st.session_state.groq_model),
    )

    st.markdown("---")
    if st.button("Clear Chat History", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_response = None
        st.rerun()


# ============================================================
# HEADER & NAVIGATION TABS
# ============================================================

st.markdown(
    """
    <div class="documind-header">
        <h1>DocuMind AI</h1>
        <p>Intelligent Multi-Document Knowledge Assistant — Hybrid Search, Cross-Encoder Reranking, Source Citations &amp; Conversational Memory</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_docs, tab_context, tab_dash, tab_eval = st.tabs(
    [
        "Chat",
        "Documents",
        "Sources & Context",
        "Dashboard",
        "Retrieval Evaluation",
    ]
)

# ============================================================
# TAB 1: CONVERSATIONAL CHAT INTERFACE
# ============================================================

with tab_chat:
    total_chunks = vector_db.count()
    st.caption(
        f"Mode: **{st.session_state.retrieval_mode.upper()}** | "
        f"Top-K: **{st.session_state.top_k}** | "
        f"Top-N: **{st.session_state.rerank_top_n}** | "
        f"Reranker: **{'ON' if st.session_state.use_reranker else 'OFF'}** | "
        f"Filter: **{st.session_state.source_filter}** | "
        f"Indexed chunks: **{total_chunks}**"
    )

    if total_chunks == 0:
        st.info(
            "No PDF documents are indexed yet. Open the **Documents** tab to upload PDFs "
            "or load the built-in synthetic sample documents."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("standalone_query") and msg["standalone_query"] != msg.get("original_question"):
                st.markdown(
                    f'<div class="query-badge">Follow-up rewritten for retrieval: '
                    f'<strong>{msg["standalone_query"]}</strong></div>',
                    unsafe_allow_html=True,
                )
            st.markdown(msg["content"])
            citations = msg.get("citations") or []
            if citations:
                pills = " ".join(
                    f'<span class="citation-pill">{c["label"]}</span>' for c in citations
                )
                st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)
            if msg.get("timings_ms"):
                t = msg["timings_ms"]
                st.caption(
                    f"Retrieval: {t['retrieval']:.0f} ms | Generation: {t['generation']:.0f} ms | "
                    f"Total: {t['total']:.0f} ms"
                )

    prompt = st.chat_input(
        "Ask a question or follow-up about your uploaded PDFs...",
        disabled=(total_chunks == 0),
    )

    if prompt:
        history_snapshot = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context, reranking passages, and generating answer..."):
                try:
                    rag = build_rag_service()
                    result = rag.answer_question(
                        prompt,
                        chat_history=history_snapshot,
                        mode=st.session_state.retrieval_mode,
                        top_k=int(st.session_state.top_k),
                        rerank_top_n=int(st.session_state.rerank_top_n),
                        use_reranker=bool(st.session_state.use_reranker),
                        source_filter=st.session_state.source_filter,
                        min_rerank_score=float(st.session_state.min_relevance_score),
                    )
                    st.session_state.last_response = result

                    if result["standalone_query"] != prompt.strip():
                        st.markdown(
                            f'<div class="query-badge">Follow-up rewritten for retrieval: '
                            f'<strong>{result["standalone_query"]}</strong></div>',
                            unsafe_allow_html=True,
                        )

                    if result["abstained"]:
                        st.warning(result["answer"])
                        st.caption(f"Guardrail note: {result['relevance_reason']}")
                    else:
                        st.markdown(result["answer"])

                    citations = result.get("citations") or []
                    if citations:
                        pills = " ".join(
                            f'<span class="citation-pill">{c["label"]}</span>' for c in citations
                        )
                        st.markdown(f"**Sources:** {pills}", unsafe_allow_html=True)

                    t = result["timings_ms"]
                    st.caption(
                        f"Retrieval: {t['retrieval']:.0f} ms | Generation: {t['generation']:.0f} ms | "
                        f"Total: {t['total']:.0f} ms"
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "citations": citations,
                            "timings_ms": t,
                            "original_question": prompt.strip(),
                            "standalone_query": result["standalone_query"],
                        }
                    )
                except EnvironmentError as env_err:
                    safe_msg = sanitize_error_message(env_err)
                    st.error(safe_msg)
                except Exception as exc:
                    safe_msg = sanitize_error_message(exc)
                    logger.exception("Chat pipeline error")
                    st.error(f"Error generating response: {safe_msg}")

# ============================================================
# TAB 2: DOCUMENT UPLOAD & MANAGEMENT
# ============================================================

with tab_docs:
    st.subheader("Upload & Manage PDF Documents")
    col_up, col_opts = st.columns([2, 1])

    with col_up:
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

    with col_opts:
        dup_policy = st.radio(
            "Duplicate Handling",
            options=["Skip duplicates", "Replace existing"],
            index=0,
            help="Duplicates are detected using SHA-256 content hashes and filenames.",
        )

    if uploaded_files and st.button("Index Uploaded PDFs", type="primary"):
        progress = st.progress(0, text="Starting PDF ingestion...")
        added_chunks_total = 0
        skipped_total = 0
        replaced_total = 0
        errors: list[str] = []

        for idx, up_file in enumerate(uploaded_files, start=1):
            progress.progress(
                idx / len(uploaded_files),
                text=f"Processing {up_file.name} ({idx}/{len(uploaded_files)})...",
            )
            try:
                raw_bytes = PDFLoader.read_uploaded_stream(up_file)
                page_docs = PDFLoader.load_from_bytes(up_file.name, raw_bytes, UPLOADS_DIR)
                chunks = Chunker.split(
                    page_docs,
                    chunk_size=int(st.session_state.chunk_size),
                    chunk_overlap=int(st.session_state.chunk_overlap),
                )
                stats = vector_db.add_documents(
                    chunks,
                    skip_duplicates=(dup_policy == "Skip duplicates"),
                    replace_existing=(dup_policy == "Replace existing"),
                )
                added_chunks_total += stats["added"]
                skipped_total += stats["skipped_duplicates"]
                replaced_total += stats["replaced"]
            except Exception as exc:
                errors.append(f"{up_file.name}: {sanitize_error_message(exc)}")

        progress.empty()
        if added_chunks_total > 0:
            st.success(
                f"Indexed {added_chunks_total} chunk(s) (replaced {replaced_total} document(s), "
                f"skipped {skipped_total} duplicate(s))."
            )
        elif skipped_total > 0:
            st.info(f"Skipped {skipped_total} duplicate document(s) already present in ChromaDB.")
        for err in errors:
            st.error(err)
        st.rerun()

    st.markdown("---")
    c_sample, c_clear = st.columns([1, 1])

    with c_sample:
        if st.button("Load Built-in Synthetic Sample PDFs", width="stretch"):
            sample_pdfs = sorted(SAMPLE_DOCS_DIR.glob("*.pdf"))
            if not sample_pdfs:
                st.error("Sample PDFs not found. Run `python scripts/generate_sample_docs.py`.")
            else:
                with st.spinner("Indexing sample PDFs into persistent ChromaDB..."):
                    added = 0
                    skipped = 0
                    for pdf_path in sample_pdfs:
                        page_docs = PDFLoader.load_pdf(pdf_path)
                        chunks = Chunker.split(
                            page_docs,
                            chunk_size=int(st.session_state.chunk_size),
                            chunk_overlap=int(st.session_state.chunk_overlap),
                        )
                        res = vector_db.add_documents(chunks, skip_duplicates=True)
                        added += res["added"]
                        skipped += res["skipped_duplicates"]
                st.success(f"Sample load complete: {added} new chunk(s) added, {skipped} duplicate(s) skipped.")
                st.rerun()

    with c_clear:
        if st.button("Clear Entire Knowledge Base", width="stretch"):
            removed = vector_db.clear()
            st.session_state.messages = []
            st.session_state.last_response = None
            st.warning(f"Cleared {removed} chunk(s) from persistent ChromaDB.")
            st.rerun()

    st.markdown("### Indexed Documents")
    current_docs = vector_db.list_indexed_documents()
    if current_docs:
        for doc in current_docs:
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
            c1.markdown(f"**{doc['source']}**\n\n`doc_id: {doc['doc_id']}`")
            c2.write(f"Pages: {doc['pages_indexed']} / {doc['total_pages']}")
            c3.write(f"Chunks: {doc['chunks']}")
            if c4.button("Delete", key=f"del_{doc['doc_id']}"):
                vector_db.delete_by_source(doc["source"])
                st.rerun()
    else:
        st.caption("No documents stored in ChromaDB yet.")

# ============================================================
# TAB 3: SOURCE REFERENCES & CONTEXT VIEWER
# ============================================================

with tab_context:
    st.subheader("Retrieved Context & Scoring Inspector")

    inspect_q = st.text_input(
        "Test retrieval directly (works offline without GROQ_API_KEY):",
        placeholder="e.g., What are the RPO and RTO targets?",
    )
    if st.button("Run Retrieval Only") and inspect_q.strip():
        if vector_db.count() == 0:
            st.warning("Upload and index PDF documents first.")
        else:
            with st.spinner("Running retrieval pipeline..."):
                retriever = HybridRetriever(
                    vector_db,
                    reranker=get_reranker() if st.session_state.use_reranker else None,
                )
                cands = retriever.retrieve(
                    inspect_q.strip(),
                    mode=st.session_state.retrieval_mode,
                    top_k=int(st.session_state.top_k),
                    rerank_top_n=int(st.session_state.rerank_top_n),
                    use_reranker=bool(st.session_state.use_reranker),
                    source_filter=st.session_state.source_filter,
                )
                is_rel, reason = RAGService.assess_relevance(
                    cands,
                    mode=st.session_state.retrieval_mode,
                    use_reranker=bool(st.session_state.use_reranker),
                    min_rerank_score=float(st.session_state.min_relevance_score),
                )
                st.session_state.last_response = {
                    "question": inspect_q.strip(),
                    "standalone_query": inspect_q.strip(),
                    "mode": st.session_state.retrieval_mode,
                    "use_reranker": st.session_state.use_reranker,
                    "relevance_reason": reason,
                    "abstained": not is_rel,
                    "context": [c.to_dict() for c in cands],
                }

    last = st.session_state.last_response
    if not last:
        st.info("Ask a question in **Chat** or run an offline retrieval test above to inspect passages and scores.")
    else:
        st.markdown(f"**Query:** `{last['question']}`")
        if last.get("standalone_query") and last["standalone_query"] != last["question"]:
            st.markdown(f"**Rewritten Standalone Query:** `{last['standalone_query']}`")
        st.markdown(
            f"**Pipeline:** `{last['mode']}` | **Reranker:** `{'ON' if last['use_reranker'] else 'OFF'}` | "
            f"**Relevance:** {last.get('relevance_reason', '')}"
        )

        ctx = last.get("context") or []
        if not ctx:
            st.warning("No context chunks were retrieved.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "Rank": c["final_rank"],
                        "Citation": c["citation"],
                        "Matched By": ", ".join(c["retrieval_sources"]),
                        "Semantic": c["semantic_score"],
                        "BM25": c["bm25_score"],
                        "RRF": c["rrf_score"],
                        "Cross-Encoder": c["rerank_score"],
                        "Chunk ID": c["chunk_id"],
                    }
                    for c in ctx
                ]
            )
            st.dataframe(df, width="stretch", hide_index=True)

            for c in ctx:
                with st.expander(
                    f"Rank #{c['final_rank']} — {c['citation']} "
                    f"(Cross-Encoder: {c['rerank_score']} | Semantic: {c['semantic_score']} | BM25: {c['bm25_score']})"
                ):
                    st.write(c["content"])
                    st.caption(f"Chunk ID: `{c['chunk_id']}` | Sources: {', '.join(c['retrieval_sources'])}")

# ============================================================
# TAB 4: DASHBOARD
# ============================================================

with tab_dash:
    st.subheader("System & Knowledge Base Dashboard")
    docs_now = vector_db.list_indexed_documents()
    total_pages = sum(int(d["pages_indexed"] or 0) for d in docs_now)
    total_chunks_now = vector_db.count()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed PDFs", len(docs_now))
    m2.metric("Indexed Pages", total_pages)
    m3.metric("Stored Chunks", total_chunks_now)
    m4.metric("Chat Messages", len(st.session_state.messages))

    st.markdown("### Active Pipeline Configuration")
    cfg_df = pd.DataFrame(
        [
            {"Component": "Vector Database", "Value": f"ChromaDB (persistent: {DB_DIRECTORY})"},
            {"Component": "Embedding Model", "Value": EMBEDDING_MODEL},
            {"Component": "Reranker Model", "Value": RERANKER_MODEL},
            {"Component": "Groq LLM Model", "Value": st.session_state.groq_model},
            {"Component": "Groq API Key", "Value": "Configured" if is_groq_configured() else "Missing (set GROQ_API_KEY in .env)"},
            {"Component": "Retrieval Mode", "Value": st.session_state.retrieval_mode},
            {"Component": "Chunk Size / Overlap", "Value": f"{st.session_state.chunk_size} / {st.session_state.chunk_overlap} chars"},
            {"Component": "Top-K / Rerank Top-N", "Value": f"{st.session_state.top_k} / {st.session_state.rerank_top_n}"},
        ]
    )
    st.dataframe(cfg_df, width="stretch", hide_index=True)

    if docs_now:
        st.markdown("### Document Inventory")
        inv_df = pd.DataFrame(
            [
                {
                    "Filename": d["source"],
                    "Doc ID": d["doc_id"],
                    "Pages Indexed": d["pages_indexed"],
                    "Chunks": d["chunks"],
                    "Ingested (UTC)": d["ingested_at"],
                }
                for d in docs_now
            ]
        )
        st.dataframe(inv_df, width="stretch", hide_index=True)

# ============================================================
# TAB 5: RETRIEVAL EVALUATION (LABELLED QA DATASET)
# ============================================================

with tab_eval:
    st.subheader("Labelled QA Retrieval Evaluation")
    st.write(
        "Evaluates **Semantic**, **BM25**, **Hybrid RRF**, and **Hybrid RRF + Cross-Encoder Reranking** "
        "against `data/eval_dataset.json` (real Precision@N, Recall@N, HitRate@N, MRR, and abstention metrics)."
    )

    if st.button("Run Retrieval Benchmark", type="primary"):
        if vector_db.count() == 0:
            st.warning("Load the synthetic sample PDFs in the **Documents** tab first.")
        elif not EVAL_DATASET_PATH.exists():
            st.error(f"Evaluation dataset not found at `{EVAL_DATASET_PATH}`.")
        else:
            with st.spinner("Running benchmark across 4 retrieval configurations..."):
                dataset = load_eval_dataset(EVAL_DATASET_PATH)
                retriever = HybridRetriever(vector_db, reranker=get_reranker())
                runs = []
                for label, mode, use_r in [
                    ("Semantic", "semantic", False),
                    ("BM25", "bm25", False),
                    ("Hybrid RRF", "hybrid", False),
                    ("Hybrid RRF + Cross-Encoder", "hybrid", True),
                ]:
                    res = evaluate_retriever(
                        retriever,
                        dataset,
                        mode=mode,
                        top_k=int(st.session_state.top_k),
                        rerank_top_n=int(st.session_state.rerank_top_n),
                        use_reranker=use_r,
                        min_rerank_score=float(st.session_state.min_relevance_score),
                    )
                    runs.append({"pipeline": label, **res})
                st.session_state.eval_results = runs

    if st.session_state.eval_results:
        summary_rows = [
            {
                "Pipeline": r["pipeline"],
                "HitRate@N": f"{r['metrics']['hit_rate_at_n']:.1%}",
                "Precision@N": round(r["metrics"]["precision_at_n"], 3),
                "Recall@N": f"{r['metrics']['recall_at_n']:.1%}",
                "MRR": round(r["metrics"]["mrr"], 3),
                "Keyword Coverage": f"{r['metrics']['keyword_coverage']:.1%}",
                "Abstention Rate": f"{r['metrics']['abstention_rate']:.1%}",
            }
            for r in st.session_state.eval_results
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        best = st.session_state.eval_results[-1]
        with st.expander(f"Per-Query Details — {best['pipeline']}"):
            st.dataframe(pd.DataFrame(best["details"]), width="stretch", hide_index=True)