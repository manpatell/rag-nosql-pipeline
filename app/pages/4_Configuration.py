import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

st.set_page_config(
    page_title="Configuration — RAG Pipeline",
    page_icon=":material/settings:",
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
    .info-note {
        background: #eff6ff; border-left: 3px solid #2563eb;
        padding: 0.7rem 1rem; border-radius: 0 6px 6px 0;
        font-size: 0.85rem; color: #1e40af; margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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

# ─── Load current settings ───────────────────────────────────────────────────

try:
    from rag_pipeline.config import get_settings
    current = get_settings()
    loaded = True
except Exception:
    current = None
    loaded = False

st.markdown("## Configuration")
st.caption("Runtime settings for the RAG pipeline. Changes apply to the current session only — edit .env for persistence.")
st.divider()

st.markdown(
    '<div class="info-note">'
    'Settings here reflect values loaded from your <code>.env</code> file. '
    'To persist changes, update <code>.env</code> and restart the application.'
    '</div>',
    unsafe_allow_html=True,
)

tab_db, tab_emb, tab_ret, tab_llm = st.tabs([
    "Database Connections",
    "Embedding Model",
    "Retrieval",
    "Language Model",
])

# ─── Database tab ────────────────────────────────────────────────────────────

with tab_db:
    st.markdown('<div class="section-title">Qdrant Vector Store</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        qdrant_host = st.text_input(
            "Host", value=current.qdrant.host if loaded else "localhost"
        )
        qdrant_port = st.number_input(
            "Port", value=current.qdrant.port if loaded else 6333, step=1
        )
    with col2:
        qdrant_collection = st.text_input(
            "Collection name",
            value=current.qdrant.collection_name if loaded else "rag_documents",
        )
        qdrant_api_key = st.text_input(
            "API key (Qdrant Cloud only)",
            type="password",
            value=current.qdrant.api_key or "" if loaded else "",
        )

    if st.button("Test Qdrant Connection", key="test_qdrant"):
        try:
            from rag_pipeline.database.qdrant_store import QdrantVectorStore

            qs = QdrantVectorStore(
                host=qdrant_host,
                port=qdrant_port,
                collection_name=qdrant_collection,
                api_key=qdrant_api_key or None,
            )
            ok = qs.health_check()
            if ok:
                st.success(f"Connected to Qdrant at {qdrant_host}:{qdrant_port}")
            else:
                st.error("Connection test failed — check host and port.")
        except Exception as exc:
            st.error(f"Connection failed: {exc}")

    st.divider()
    st.markdown('<div class="section-title">MongoDB Document Store</div>', unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        mongo_uri = st.text_input(
            "Connection URI",
            value=current.mongo.uri if loaded else "mongodb://localhost:27017",
        )
    with col4:
        mongo_db = st.text_input(
            "Database name",
            value=current.mongo.db_name if loaded else "rag_pipeline",
        )

    if st.button("Test MongoDB Connection", key="test_mongo"):
        try:
            from rag_pipeline.database.mongo_store import MongoDocumentStore

            ms = MongoDocumentStore(uri=mongo_uri, db_name=mongo_db)
            ok = ms.health_check()
            st.success("Connected to MongoDB.") if ok else st.error("Connection failed.")
        except Exception as exc:
            st.error(f"Connection failed: {exc}")

    st.divider()
    st.markdown('<div class="section-title">Redis Cache</div>', unsafe_allow_html=True)

    col5, col6 = st.columns(2)
    with col5:
        redis_host = st.text_input("Host", value=current.redis.host if loaded else "localhost", key="r_host")
        redis_port = st.number_input("Port", value=current.redis.port if loaded else 6379, step=1, key="r_port")
    with col6:
        redis_ttl = st.number_input(
            "Cache TTL (seconds)",
            value=current.redis.ttl if loaded else 3600,
            min_value=60,
            max_value=86400,
            step=60,
        )
        redis_password = st.text_input(
            "Password (if required)", type="password", value=""
        )

    if st.button("Test Redis Connection", key="test_redis"):
        try:
            from rag_pipeline.database.redis_cache import RedisQueryCache

            rc = RedisQueryCache(
                host=redis_host, port=redis_port, password=redis_password or None
            )
            ok = rc.health_check()
            if ok:
                stats = rc.stats()
                st.success(
                    f"Connected to Redis. Keys: {stats.get('total_keys', '?')}, "
                    f"Hit rate: {stats.get('hit_rate', '?')}%"
                )
            else:
                st.error("Ping failed.")
        except Exception as exc:
            st.error(f"Connection failed: {exc}")

# ─── Embedding tab ───────────────────────────────────────────────────────────

with tab_emb:
    st.markdown('<div class="section-title">Embedding Model</div>', unsafe_allow_html=True)

    emb_model = st.selectbox(
        "Model",
        options=[
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-base-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
            "openai/text-embedding-3-small",
            "openai/text-embedding-3-large",
        ],
        index=0 if not loaded else [
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-base-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
        ].index(current.embedding.model)
        if current.embedding.model in [
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-base-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
        ]
        else 0,
        help="BGE-large gives the best retrieval quality; MiniLM-L6-v2 is fastest on CPU.",
    )

    use_openai_emb = emb_model.startswith("openai/")

    if use_openai_emb:
        st.info("OpenAI embeddings require OPENAI_API_KEY to be set in .env")

    emb_device = st.selectbox(
        "Device",
        options=["cpu", "cuda", "mps"],
        index=0,
        disabled=use_openai_emb,
    )

    emb_batch = st.slider(
        "Batch size",
        min_value=8,
        max_value=128,
        value=32,
        step=8,
        disabled=use_openai_emb,
        help="Larger batch sizes are faster but use more memory.",
    )

    st.divider()
    st.markdown('<div class="section-title">Chunking</div>', unsafe_allow_html=True)

    chunk_strategy = st.selectbox(
        "Strategy", options=["recursive", "sentence"],
        help="recursive is recommended for most document types."
    )
    c1, c2 = st.columns(2)
    with c1:
        chunk_size = st.number_input(
            "Chunk size (chars)", min_value=128, max_value=4096,
            value=current.chunking.size if loaded else 512, step=64,
        )
    with c2:
        chunk_overlap = st.number_input(
            "Overlap (chars)", min_value=0, max_value=512,
            value=current.chunking.overlap if loaded else 64, step=16,
        )

# ─── Retrieval tab ───────────────────────────────────────────────────────────

with tab_ret:
    st.markdown('<div class="section-title">Vector Search</div>', unsafe_allow_html=True)

    ret_mode = st.selectbox(
        "Default retrieval mode",
        options=["hybrid", "dense", "sparse"],
        index=0,
    )
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        ret_top_k = st.number_input(
            "Top-K", min_value=1, max_value=50,
            value=current.retrieval.top_k if loaded else 6,
        )
        ret_threshold = st.slider(
            "Score threshold",
            min_value=0.0, max_value=1.0,
            value=current.retrieval.score_threshold if loaded else 0.35,
            step=0.05,
        )
    with col_r2:
        alpha = st.slider(
            "Hybrid alpha (dense weight)",
            min_value=0.0, max_value=1.0,
            value=current.retrieval.hybrid_search_alpha if loaded else 0.5,
            step=0.05,
            help="1.0 = pure dense, 0.0 = pure sparse",
        )

    st.divider()
    st.markdown('<div class="section-title">Reranker</div>', unsafe_allow_html=True)

    use_reranker = st.toggle(
        "Enable cross-encoder reranking",
        value=current.retrieval.use_reranker if loaded else True,
    )
    reranker_model = st.selectbox(
        "Reranker model",
        options=[
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cross-encoder/ms-marco-MiniLM-L-12-v2",
            "BAAI/bge-reranker-base",
        ],
        disabled=not use_reranker,
    )
    rerank_top_n = st.number_input(
        "Rerank top-N", min_value=1, max_value=20,
        value=current.retrieval.rerank_top_n if loaded else 3,
        disabled=not use_reranker,
    )

# ─── LLM tab ─────────────────────────────────────────────────────────────────

with tab_llm:
    st.markdown('<div class="section-title">OpenAI Language Model</div>', unsafe_allow_html=True)

    llm_model = st.selectbox(
        "Model",
        options=["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        index=0,
        help="gpt-4o is the recommended default for production quality answers.",
    )
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        temperature = st.slider(
            "Temperature",
            min_value=0.0, max_value=1.0,
            value=current.llm.temperature if loaded else 0.1,
            step=0.05,
            help="Lower values produce more deterministic, factual responses.",
        )
    with col_l2:
        max_tokens = st.number_input(
            "Max output tokens",
            min_value=128, max_value=4096,
            value=current.llm.max_tokens if loaded else 1024,
            step=128,
        )

    st.divider()
    st.markdown('<div class="section-title">API Credentials</div>', unsafe_allow_html=True)

    api_key_display = st.text_input(
        "OpenAI API key",
        value="sk-..." if not (loaded and current.llm.api_key) else "sk-***" + current.llm.api_key[-4:],
        type="password",
        help="Set OPENAI_API_KEY in your .env file. Do not commit the key to version control.",
    )

    use_local = st.toggle(
        "Use local embeddings (no API cost)",
        value=current.llm.use_local_embeddings if loaded else True,
        help="When enabled, embeddings are computed locally using the HuggingFace model above.",
    )

st.divider()

save_col, reset_col, _ = st.columns([2, 2, 6])
with save_col:
    if st.button("Save to session", type="primary", use_container_width=True):
        st.session_state["runtime_config"] = {
            "qdrant": {"host": qdrant_host, "port": qdrant_port, "collection": qdrant_collection},
            "retrieval": {"mode": ret_mode, "top_k": ret_top_k, "threshold": ret_threshold, "alpha": alpha},
            "llm": {"model": llm_model, "temperature": temperature, "max_tokens": max_tokens},
            "embedding": {"model": emb_model, "device": emb_device},
            "chunking": {"strategy": chunk_strategy, "size": chunk_size, "overlap": chunk_overlap},
        }
        st.success("Configuration saved to session state.")

with reset_col:
    if st.button("Reset to defaults", use_container_width=True):
        st.session_state.pop("runtime_config", None)
        st.rerun()
