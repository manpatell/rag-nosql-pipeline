import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

st.set_page_config(
    page_title="Document Management — RAG Pipeline",
    page_icon=":material/folder_open:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
    .block-container { padding-top: 1.5rem; }
    .section-title {
        font-size: 1rem; font-weight: 600; color: #374151;
        border-bottom: 2px solid #e5e7eb; padding-bottom: 0.5rem; margin-bottom: 1rem;
    }
    .status-completed { color: #15803d; font-weight: 600; }
    .status-failed    { color: #b91c1c; font-weight: 600; }
    .status-processing { color: #a16207; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## RAG NoSQL Pipeline")
    st.caption("v1.0.0")
    st.divider()
    st.markdown("**Navigation**")
    st.page_link("Home.py", label="Dashboard", icon=":material/dashboard:")
    st.page_link("pages/1_Document_Management.py", label="Document Management", icon=":material/folder_open:")
    st.page_link("pages/2_Query_Interface.py", label="Query Interface", icon=":material/search:")
    st.page_link("pages/3_Analytics.py", label="Analytics", icon=":material/bar_chart:")
    st.page_link("pages/4_Configuration.py", label="Configuration", icon=":material/settings:")


# ─── Page ────────────────────────────────────────────────────────────────────

st.markdown("## Document Management")
st.caption("Upload, inspect, and remove documents from the knowledge base")
st.divider()

upload_col, config_col = st.columns([3, 2])

# ─── Upload panel ────────────────────────────────────────────────────────────

with upload_col:
    st.markdown('<div class="section-title">Upload Documents</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drag and drop files here or click to browse",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, Markdown, CSV. Max 200 MB per file.",
        label_visibility="visible",
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected**")
        for f in uploaded_files:
            size_kb = f.size / 1024
            st.caption(f"{f.name}  —  {size_kb:.1f} KB")

    ingest_btn = st.button(
        "Start Ingestion",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if ingest_btn and uploaded_files:
        try:
            from rag_pipeline.config import get_settings
            from rag_pipeline.database.mongo_store import MongoDocumentStore
            from rag_pipeline.database.qdrant_store import QdrantVectorStore
            from rag_pipeline.embeddings.encoder import build_encoder
            from rag_pipeline.pipeline.ingestion import IngestionPipeline
            from rag_pipeline.utils.chunker import DocumentChunker

            settings = get_settings()
            encoder = build_encoder(
                use_local=settings.llm.use_local_embeddings,
                model_name=settings.embedding.model,
                device=settings.embedding.device,
                openai_api_key=settings.llm.api_key,
            )
            chunker = DocumentChunker(
                strategy=settings.chunking.strategy,
                chunk_size=settings.chunking.size,
                chunk_overlap=settings.chunking.overlap,
            )
            qdrant = QdrantVectorStore(
                host=settings.qdrant.host,
                port=settings.qdrant.port,
                collection_name=settings.qdrant.collection_name,
            )
            mongo = MongoDocumentStore(
                uri=settings.mongo.uri,
                db_name=settings.mongo.db_name,
            )
            pipeline = IngestionPipeline(
                qdrant=qdrant, mongo=mongo, encoder=encoder, chunker=chunker
            )

            progress_bar = st.progress(0, text="Initialising...")
            results = []

            for i, file in enumerate(uploaded_files):
                progress_bar.progress(
                    (i) / len(uploaded_files),
                    text=f"Processing {file.name}...",
                )
                result = pipeline.ingest(data=file.getvalue(), filename=file.name)
                results.append(result)

            progress_bar.progress(1.0, text="Done")

            ok = [r for r in results if r.status == "completed"]
            failed = [r for r in results if r.status == "failed"]

            if ok:
                st.success(
                    f"{len(ok)} document(s) ingested successfully. "
                    f"Total chunks: {sum(r.chunk_count for r in ok):,}"
                )
            if failed:
                for r in failed:
                    st.error(f"Failed: {r.filename} — {r.error}")

        except Exception as exc:
            st.error(f"Ingestion pipeline unavailable: {exc}")
            st.info(
                "Ensure Qdrant, MongoDB are running and your .env is configured correctly."
            )

# ─── Chunking config panel ───────────────────────────────────────────────────

with config_col:
    st.markdown('<div class="section-title">Ingestion Settings</div>', unsafe_allow_html=True)

    with st.form("ingestion_config"):
        strategy = st.selectbox(
            "Chunking strategy",
            options=["recursive", "sentence"],
            help="recursive splits by character separators; sentence splits on sentence boundaries.",
        )
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=128,
            max_value=4096,
            value=512,
            step=64,
        )
        chunk_overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=512,
            value=64,
            step=16,
        )
        save_btn = st.form_submit_button("Save Settings", use_container_width=True)
        if save_btn:
            st.session_state["ingestion_config"] = {
                "strategy": strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            }
            st.success("Settings saved for this session.")

st.divider()

# ─── Document table ──────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Knowledge Base</div>', unsafe_allow_html=True)

filter_col, search_col, _ = st.columns([2, 3, 3])
with filter_col:
    status_filter = st.selectbox(
        "Filter by status",
        options=["All", "completed", "processing", "failed"],
        label_visibility="collapsed",
    )
with search_col:
    search_term = st.text_input(
        "Search documents",
        placeholder="Filter by filename...",
        label_visibility="collapsed",
    )

try:
    from rag_pipeline.config import get_settings
    from rag_pipeline.database.mongo_store import MongoDocumentStore

    settings = get_settings()
    mongo = MongoDocumentStore(uri=settings.mongo.uri, db_name=settings.mongo.db_name)

    status_arg = None if status_filter == "All" else status_filter
    records = mongo.list_documents(status=status_arg, limit=200)

    if search_term:
        records = [r for r in records if search_term.lower() in r.filename.lower()]

    if records:
        rows = []
        for r in records:
            rows.append({
                "Document ID": r.document_id[:8] + "...",
                "Filename": r.filename,
                "Type": r.file_type.upper(),
                "Size": f"{r.file_size_bytes / 1024:.1f} KB",
                "Chunks": r.chunk_count,
                "Status": r.status,
                "Ingested": r.created_at.strftime("%Y-%m-%d %H:%M")
                            if r.created_at else "",
            })
        df = pd.DataFrame(rows)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Status": st.column_config.TextColumn(width="small"),
                "Chunks": st.column_config.NumberColumn(format="%d"),
            },
        )

        st.caption(f"{len(records)} document(s) shown")

        st.markdown("**Delete a document**")
        del_id = st.text_input(
            "Enter Document ID to delete (full ID)",
            placeholder="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            label_visibility="visible",
        )
        del_btn = st.button("Delete Document", type="secondary")

        if del_btn and del_id:
            try:
                from rag_pipeline.database.qdrant_store import QdrantVectorStore

                settings = get_settings()
                qdrant = QdrantVectorStore(
                    host=settings.qdrant.host,
                    port=settings.qdrant.port,
                    collection_name=settings.qdrant.collection_name,
                )
                qdrant.delete_by_document_id(del_id)
                mongo.delete_document(del_id)
                st.success(f"Document {del_id} removed from vector store and metadata store.")
                st.rerun()
            except Exception as exc:
                st.error(f"Delete failed: {exc}")
    else:
        st.info("No documents found. Upload files above to populate the knowledge base.")

except Exception as exc:
    st.warning(
        f"Could not connect to the document store: {exc}  \n"
        "Start MongoDB and configure your .env file, then reload."
    )
    # Show demo table so the UI still looks useful
    demo_data = {
        "Filename": ["technical_spec_v3.pdf", "onboarding_guide.docx", "faq.md", "dataset_summary.csv"],
        "Type": ["PDF", "DOCX", "MD", "CSV"],
        "Size": ["1.2 MB", "340 KB", "28 KB", "89 KB"],
        "Chunks": [284, 67, 12, 45],
        "Status": ["completed", "completed", "completed", "completed"],
        "Ingested": ["2024-11-02 09:14", "2024-11-01 15:30", "2024-10-28 11:00", "2024-10-28 11:02"],
    }
    st.dataframe(pd.DataFrame(demo_data), use_container_width=True, hide_index=True)
    st.caption("Demo data — connect to MongoDB to manage real documents")
