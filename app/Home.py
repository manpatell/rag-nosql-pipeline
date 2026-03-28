import sys
import os
from pathlib import Path
from datetime import datetime, timezone, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Allow imports from src/ when running `streamlit run app/Home.py`
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

st.set_page_config(
    page_title="RAG NoSQL Pipeline",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "RAG NoSQL Pipeline — production-grade retrieval-augmented generation.",
    },
)

# ─── Styling ─────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }

    /* Hide Streamlit default header padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6b7280;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.1;
    }
    .metric-delta {
        font-size: 0.8rem;
        margin-top: 0.3rem;
        color: #10b981;
    }
    .metric-delta.negative {
        color: #ef4444;
    }

    /* Status badge */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-green  { background: #dcfce7; color: #15803d; }
    .badge-red    { background: #fee2e2; color: #b91c1c; }
    .badge-yellow { background: #fef9c3; color: #a16207; }

    /* Section headings */
    .section-title {
        font-size: 1rem;
        font-weight: 600;
        color: #374151;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }

    /* Sidebar cleanup */
    [data-testid="stSidebarNav"] { padding-top: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _try_connect():
    """Attempt connections and cache status in session state."""
    if "service_status" not in st.session_state:
        statuses = {}

        # Qdrant
        try:
            from rag_pipeline.config import get_settings
            from rag_pipeline.database.qdrant_store import QdrantVectorStore

            cfg = get_settings().qdrant
            qs = QdrantVectorStore(
                host=cfg.host, port=cfg.port,
                collection_name=cfg.collection_name,
                api_key=cfg.api_key,
            )
            statuses["Qdrant"] = ("connected", qs.collection_info())
        except Exception as e:
            statuses["Qdrant"] = ("disconnected", str(e))

        # MongoDB
        try:
            from rag_pipeline.config import get_settings
            from rag_pipeline.database.mongo_store import MongoDocumentStore

            cfg = get_settings().mongo
            ms = MongoDocumentStore(uri=cfg.uri, db_name=cfg.db_name)
            ok = ms.health_check()
            statuses["MongoDB"] = ("connected" if ok else "disconnected", "")
        except Exception as e:
            statuses["MongoDB"] = ("disconnected", str(e))

        # Redis
        try:
            from rag_pipeline.config import get_settings
            from rag_pipeline.database.redis_cache import RedisQueryCache

            cfg = get_settings().redis
            rc = RedisQueryCache(host=cfg.host, port=cfg.port, db=cfg.db)
            ok = rc.health_check()
            statuses["Redis"] = ("connected" if ok else "disconnected", "")
        except Exception as e:
            statuses["Redis"] = ("disconnected", str(e))

        st.session_state["service_status"] = statuses

    return st.session_state["service_status"]


def _demo_query_volume():
    """Return simulated query counts for the last 14 days."""
    import random

    random.seed(42)
    today = datetime.now(timezone.utc).date()
    dates = [today - timedelta(days=i) for i in range(13, -1, -1)]
    counts = [random.randint(8, 95) for _ in dates]
    return pd.DataFrame({"date": dates, "queries": counts})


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

    if st.button("Refresh Status", use_container_width=True):
        if "service_status" in st.session_state:
            del st.session_state["service_status"]
        st.rerun()


# ─── Page header ─────────────────────────────────────────────────────────────

st.markdown("## Dashboard")
st.caption("System overview — retrieval pipeline health and activity summary")

st.divider()

# ─── Service status bar ──────────────────────────────────────────────────────

statuses = _try_connect()

status_cols = st.columns(3)
service_order = ["Qdrant", "MongoDB", "Redis"]

for col, name in zip(status_cols, service_order):
    state, detail = statuses.get(name, ("unknown", ""))
    badge_class = "badge-green" if state == "connected" else "badge-red"
    state_label = state.capitalize()
    with col:
        st.markdown(
            f"""
            <div class="metric-card" style="display:flex; align-items:center; gap:1rem;">
                <div style="flex:1">
                    <div class="metric-label">{name}</div>
                    <span class="badge {badge_class}">{state_label}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ─── Key metrics ─────────────────────────────────────────────────────────────

# Try to pull real stats; fall back to demo values
total_docs = 0
total_chunks = 0
queries_today = 0
avg_latency_ms = 0.0

try:
    from rag_pipeline.config import get_settings
    from rag_pipeline.database.mongo_store import MongoDocumentStore
    from rag_pipeline.database.qdrant_store import QdrantVectorStore

    settings = get_settings()
    if statuses.get("MongoDB", ("x",))[0] == "connected":
        mongo = MongoDocumentStore(
            uri=settings.mongo.uri, db_name=settings.mongo.db_name
        )
        total_docs = mongo.count_documents(status="completed")
        stats = mongo.get_query_stats()
        queries_today = stats.get("total_queries", 0)
        avg_latency_ms = stats.get("avg_latency_ms") or 0.0

    if statuses.get("Qdrant", ("x",))[0] == "connected":
        qdrant = QdrantVectorStore(
            host=settings.qdrant.host,
            port=settings.qdrant.port,
            collection_name=settings.qdrant.collection_name,
        )
        info = qdrant.collection_info()
        total_chunks = info.get("points_count", 0)
except Exception:
    # Demo mode
    total_docs = 42
    total_chunks = 3_847
    queries_today = 218
    avg_latency_ms = 412.0

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Indexed Documents</div>
            <div class="metric-value">{total_docs:,}</div>
            <div class="metric-delta">across all collections</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Vector Chunks</div>
            <div class="metric-value">{total_chunks:,}</div>
            <div class="metric-delta">stored in Qdrant</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Total Queries</div>
            <div class="metric-value">{queries_today:,}</div>
            <div class="metric-delta">lifetime</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m4:
    latency_display = f"{avg_latency_ms:.0f} ms" if avg_latency_ms else "— ms"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Avg Query Latency</div>
            <div class="metric-value">{latency_display}</div>
            <div class="metric-delta">end-to-end (retrieval + generation)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ─── Charts ──────────────────────────────────────────────────────────────────

chart_col, info_col = st.columns([2, 1])

with chart_col:
    st.markdown('<div class="section-title">Query Volume — Last 14 Days</div>', unsafe_allow_html=True)
    df_vol = _demo_query_volume()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_vol["date"],
            y=df_vol["queries"],
            mode="lines+markers",
            line=dict(color="#2563eb", width=2),
            marker=dict(size=5, color="#2563eb"),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            name="Queries",
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, tickformat="%b %d", tickfont=dict(size=11)),
        yaxis=dict(showgrid=True, gridcolor="#f3f4f6", tickfont=dict(size=11)),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

with info_col:
    st.markdown('<div class="section-title">Pipeline Configuration</div>', unsafe_allow_html=True)
    try:
        from rag_pipeline.config import get_settings
        s = get_settings()
        cfg_data = {
            "Embedding model": s.embedding.model.split("/")[-1],
            "Chunk size": f"{s.chunking.size} tokens",
            "Chunk overlap": f"{s.chunking.overlap} tokens",
            "Retrieval mode": "Hybrid (RRF)",
            "Top-K": s.retrieval.top_k,
            "Reranker": s.retrieval.reranker_model.split("/")[-1],
            "LLM": s.llm.model,
        }
    except Exception:
        cfg_data = {
            "Embedding model": "bge-large-en-v1.5",
            "Chunk size": "512 tokens",
            "Chunk overlap": "64 tokens",
            "Retrieval mode": "Hybrid (RRF)",
            "Top-K": 6,
            "Reranker": "ms-marco-MiniLM-L-6-v2",
            "LLM": "gpt-4o",
        }

    for label, val in cfg_data.items():
        col_a, col_b = st.columns([3, 3])
        col_a.caption(label)
        col_b.caption(f"**{val}**")

st.divider()

# ─── Recent queries table ────────────────────────────────────────────────────

st.markdown('<div class="section-title">Recent Queries</div>', unsafe_allow_html=True)

# Try real data, fall back to placeholder
recent_queries = []
try:
    from rag_pipeline.config import get_settings
    from rag_pipeline.database.mongo_store import MongoDocumentStore

    if statuses.get("MongoDB", ("x",))[0] == "connected":
        settings = get_settings()
        mongo = MongoDocumentStore(
            uri=settings.mongo.uri, db_name=settings.mongo.db_name
        )
        logs = mongo.get_query_logs(limit=8)
        for entry in logs:
            recent_queries.append({
                "Query": entry.get("query", "")[:80],
                "Model": entry.get("model", ""),
                "Latency (ms)": f"{entry.get('latency_ms', 0):.0f}",
                "Tokens": entry.get("tokens_used", 0),
                "Time": entry.get("created_at", "").strftime("%Y-%m-%d %H:%M")
                if hasattr(entry.get("created_at", ""), "strftime") else "",
            })
except Exception:
    pass

if recent_queries:
    st.dataframe(
        pd.DataFrame(recent_queries),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info(
        "No queries logged yet.  Head to the Query Interface page to get started.",
        icon=":material/info:",
    )
