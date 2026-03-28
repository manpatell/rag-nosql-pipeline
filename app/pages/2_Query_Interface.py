import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

st.set_page_config(
    page_title="Query Interface — RAG Pipeline",
    page_icon=":material/search:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
    .block-container { padding-top: 1.5rem; }

    .chat-message-user {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    .chat-message-assistant {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    .chat-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #6b7280;
        margin-bottom: 0.4rem;
    }
    .source-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-left: 3px solid #2563eb;
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        font-size: 0.82rem;
        margin-top: 0.4rem;
    }
    .meta-tag {
        display: inline-block;
        background: #f3f4f6;
        color: #374151;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.75rem;
        margin-right: 6px;
    }
    .section-title {
        font-size: 1rem; font-weight: 600; color: #374151;
        border-bottom: 2px solid #e5e7eb; padding-bottom: 0.5rem; margin-bottom: 1rem;
    }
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

    st.divider()
    st.markdown("**Query settings**")

    retrieval_mode = st.selectbox(
        "Retrieval mode",
        options=["hybrid", "dense", "sparse"],
        help="hybrid uses RRF fusion of dense embeddings and BM25 keyword matching.",
    )
    top_k = st.slider("Top-K chunks", min_value=1, max_value=20, value=6)
    use_reranker = st.toggle("Cross-encoder reranking", value=True)
    score_threshold = st.slider(
        "Score threshold", min_value=0.0, max_value=1.0, value=0.35, step=0.05
    )

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("chat_history", None)
        st.rerun()

# ─── Session state ───────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# ─── Page ────────────────────────────────────────────────────────────────────

st.markdown("## Query Interface")
st.caption("Ask questions about your indexed documents — answers are grounded in the retrieved context")
st.divider()

# ─── Chat history ────────────────────────────────────────────────────────────

chat_container = st.container()

with chat_container:
    for turn in st.session_state["chat_history"]:
        st.markdown(
            f'<div class="chat-message-user">'
            f'<div class="chat-label">You</div>'
            f'{turn["query"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

        meta_html = (
            f'<span class="meta-tag">Model: {turn["model"]}</span>'
            f'<span class="meta-tag">Latency: {turn["total_latency_ms"]:.0f} ms</span>'
            f'<span class="meta-tag">Tokens: {turn["total_tokens"]}</span>'
            f'<span class="meta-tag">Mode: {turn["retrieval_mode"]}</span>'
        )
        if turn.get("reranked"):
            meta_html += '<span class="meta-tag">Reranked</span>'
        if turn.get("cached"):
            meta_html += '<span class="meta-tag">Cached</span>'

        st.markdown(
            f'<div class="chat-message-assistant">'
            f'<div class="chat-label">Answer</div>'
            f'{turn["answer"]}'
            f'<div style="margin-top:0.75rem">{meta_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if turn.get("sources"):
            with st.expander(f"Sources ({len(turn['sources'])} retrieved)", expanded=False):
                for src in turn["sources"]:
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>{src["filename"]}</strong> — chunk {src["chunk_index"]} '
                        f'&nbsp; <span style="color:#6b7280">score: {src["score"]:.4f}</span>'
                        f'<div style="margin-top:0.3rem; color:#374151">{src["excerpt"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# ─── Input ───────────────────────────────────────────────────────────────────

st.divider()

with st.form("query_form", clear_on_submit=True):
    query_input = st.text_area(
        "Enter your question",
        placeholder="What are the key findings in the uploaded documents?",
        height=80,
        label_visibility="collapsed",
    )
    submit_btn = st.form_submit_button("Submit Query", type="primary", use_container_width=False)

if submit_btn and query_input.strip():
    query = query_input.strip()

    with st.spinner("Retrieving context and generating answer..."):
        try:
            from rag_pipeline.config import get_settings
            from rag_pipeline.database.mongo_store import MongoDocumentStore
            from rag_pipeline.database.qdrant_store import QdrantVectorStore
            from rag_pipeline.database.redis_cache import RedisQueryCache
            from rag_pipeline.embeddings.encoder import build_encoder
            from rag_pipeline.pipeline.generation import GenerationPipeline, LLMClient
            from rag_pipeline.pipeline.retrieval import (
                CrossEncoderReranker,
                RetrievalPipeline,
            )

            settings = get_settings()
            config_fp = f"{retrieval_mode}|{top_k}|{use_reranker}|{score_threshold}"

            # Check cache first
            cache = RedisQueryCache(
                host=settings.redis.host,
                port=settings.redis.port,
                db=settings.redis.db,
                ttl=settings.redis.ttl,
            )
            cached = cache.get(query, config_fingerprint=config_fp)

            if cached:
                cached["cached"] = True
                st.session_state["chat_history"].append(cached)
            else:
                encoder = build_encoder(
                    use_local=settings.llm.use_local_embeddings,
                    model_name=settings.embedding.model,
                    device=settings.embedding.device,
                    openai_api_key=settings.llm.api_key,
                )
                qdrant = QdrantVectorStore(
                    host=settings.qdrant.host,
                    port=settings.qdrant.port,
                    collection_name=settings.qdrant.collection_name,
                )

                reranker = None
                if use_reranker:
                    reranker = CrossEncoderReranker(
                        model_name=settings.retrieval.reranker_model
                    )

                retrieval_pipeline = RetrievalPipeline(
                    qdrant=qdrant,
                    encoder=encoder,
                    top_k=top_k,
                    score_threshold=score_threshold,
                    mode=retrieval_mode,
                    alpha=settings.retrieval.hybrid_search_alpha,
                    reranker=reranker,
                    rerank_top_n=settings.retrieval.rerank_top_n,
                )

                llm = LLMClient(
                    api_key=settings.llm.api_key,
                    model=settings.llm.model,
                    temperature=settings.llm.temperature,
                    max_tokens=settings.llm.max_tokens,
                )
                gen_pipeline = GenerationPipeline(llm=llm)

                retrieval_result = retrieval_pipeline.retrieve(
                    query=query, mode=retrieval_mode
                )
                gen_result = gen_pipeline.generate(retrieval_result)

                mongo = MongoDocumentStore(
                    uri=settings.mongo.uri, db_name=settings.mongo.db_name
                )
                mongo.log_query(
                    query_text=query,
                    answer=gen_result.answer,
                    document_ids=[s["document_id"] for s in gen_result.sources],
                    latency_ms=gen_result.total_latency_ms,
                    tokens_used=gen_result.total_tokens,
                    model=gen_result.model,
                    retrieval_method=retrieval_mode,
                    top_k_scores=[s["score"] for s in gen_result.sources],
                )

                turn = {
                    "query": query,
                    "answer": gen_result.answer,
                    "sources": gen_result.sources,
                    "model": gen_result.model,
                    "total_latency_ms": gen_result.total_latency_ms,
                    "total_tokens": gen_result.total_tokens,
                    "retrieval_mode": retrieval_mode,
                    "reranked": gen_result.reranked,
                    "cached": False,
                }
                cache.set(query, turn, config_fingerprint=config_fp)
                st.session_state["chat_history"].append(turn)

        except Exception as exc:
            # Graceful degradation – show the error but keep the app running
            st.error(f"Pipeline error: {exc}")
            st.session_state["chat_history"].append({
                "query": query,
                "answer": (
                    f"The pipeline could not process this query. "
                    f"Ensure all services are running. Error: {exc}"
                ),
                "sources": [],
                "model": "unavailable",
                "total_latency_ms": 0,
                "total_tokens": 0,
                "retrieval_mode": retrieval_mode,
                "reranked": False,
                "cached": False,
            })

    st.rerun()

elif submit_btn and not query_input.strip():
    st.warning("Please enter a question before submitting.")
