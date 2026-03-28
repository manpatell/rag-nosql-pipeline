import sys
import random
from pathlib import Path
from datetime import datetime, timezone, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

st.set_page_config(
    page_title="Analytics — RAG Pipeline",
    page_icon=":material/bar_chart:",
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
    .kpi-card {
        background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
        padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .kpi-label { font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.05em; color: #6b7280; }
    .kpi-value { font-size: 1.8rem; font-weight: 700; color: #111827; }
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

    st.divider()
    date_range = st.selectbox("Time window", ["Last 7 days", "Last 30 days", "Last 90 days"])

# ─── Page ────────────────────────────────────────────────────────────────────

st.markdown("## Analytics")
st.caption("Retrieval quality, latency distribution, and token usage across the pipeline")
st.divider()

# ─── Load or mock data ───────────────────────────────────────────────────────

use_demo = True
query_logs: list[dict] = []

try:
    from rag_pipeline.config import get_settings
    from rag_pipeline.database.mongo_store import MongoDocumentStore

    settings = get_settings()
    mongo = MongoDocumentStore(uri=settings.mongo.uri, db_name=settings.mongo.db_name)
    query_logs = mongo.get_query_logs(limit=500)
    use_demo = len(query_logs) == 0
except Exception:
    use_demo = True

if use_demo:
    random.seed(99)
    n_days = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}[date_range]
    today = datetime.now(timezone.utc)
    for i in range(n_days * random.randint(6, 20)):
        ts = today - timedelta(
            days=random.randint(0, n_days - 1),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )
        query_logs.append({
            "query": random.choice([
                "What is the onboarding process?",
                "Summarise the technical requirements",
                "What are the data retention policies?",
                "How does authentication work?",
                "Explain the pricing tiers",
            ]),
            "latency_ms": random.gauss(420, 120),
            "tokens_used": random.randint(300, 1800),
            "model": random.choice(["gpt-4o", "gpt-4o", "gpt-4o", "gpt-4o-mini"]),
            "retrieval_method": random.choice(["hybrid", "hybrid", "dense", "sparse"]),
            "created_at": ts,
        })

# Normalise to DataFrame
df = pd.DataFrame(query_logs)
if "created_at" in df.columns:
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["date"] = df["created_at"].dt.date
else:
    df["date"] = pd.Timestamp.now().date()

# Filter by time window
n_days_filter = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}[date_range]
cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days_filter)).date()
if "date" in df.columns:
    df = df[df["date"] >= cutoff]

# ─── KPI row ─────────────────────────────────────────────────────────────────

k1, k2, k3, k4 = st.columns(4)
total_q = len(df)
avg_lat = df["latency_ms"].mean() if "latency_ms" in df.columns else 0
p95_lat = df["latency_ms"].quantile(0.95) if "latency_ms" in df.columns and total_q > 0 else 0
total_tokens = int(df["tokens_used"].sum()) if "tokens_used" in df.columns else 0

for col, label, value in [
    (k1, "Queries in Period", f"{total_q:,}"),
    (k2, "Avg Latency", f"{avg_lat:.0f} ms"),
    (k3, "P95 Latency", f"{p95_lat:.0f} ms"),
    (k4, "Total Tokens Used", f"{total_tokens:,}"),
]:
    with col:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ─── Query volume + latency distribution ────────────────────────────────────

row1_left, row1_right = st.columns([3, 2])

with row1_left:
    st.markdown('<div class="section-title">Query Volume Over Time</div>', unsafe_allow_html=True)
    if "date" in df.columns and total_q > 0:
        vol_df = df.groupby("date").size().reset_index(name="count")
        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Bar(
                x=vol_df["date"],
                y=vol_df["count"],
                marker_color="#2563eb",
                opacity=0.85,
            )
        )
        fig_vol.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(showgrid=False, tickformat="%b %d"),
            yaxis=dict(showgrid=True, gridcolor="#f3f4f6", title="Queries"),
            showlegend=False,
        )
        st.plotly_chart(fig_vol, use_container_width=True)
    else:
        st.info("No data in the selected time window.")

with row1_right:
    st.markdown('<div class="section-title">Retrieval Mode Breakdown</div>', unsafe_allow_html=True)
    if "retrieval_method" in df.columns and total_q > 0:
        mode_counts = df["retrieval_method"].value_counts()
        fig_pie = go.Figure(
            go.Pie(
                labels=mode_counts.index.tolist(),
                values=mode_counts.values.tolist(),
                hole=0.45,
                marker=dict(colors=["#2563eb", "#7c3aed", "#0891b2", "#059669"]),
                textinfo="label+percent",
                showlegend=False,
            )
        )
        fig_pie.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No retrieval data available.")

# ─── Latency distribution ────────────────────────────────────────────────────

row2_left, row2_right = st.columns(2)

with row2_left:
    st.markdown('<div class="section-title">End-to-End Latency Distribution</div>', unsafe_allow_html=True)
    if "latency_ms" in df.columns and total_q > 0:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=df["latency_ms"].clip(upper=3000),
                nbinsx=40,
                marker_color="#2563eb",
                opacity=0.75,
            )
        )
        fig_hist.update_layout(
            height=260,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(title="Latency (ms)", showgrid=False),
            yaxis=dict(title="Count", showgrid=True, gridcolor="#f3f4f6"),
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

with row2_right:
    st.markdown('<div class="section-title">Token Usage by Model</div>', unsafe_allow_html=True)
    if "model" in df.columns and "tokens_used" in df.columns and total_q > 0:
        token_df = df.groupby("model")["tokens_used"].sum().reset_index()
        fig_bar = go.Figure(
            go.Bar(
                x=token_df["model"],
                y=token_df["tokens_used"],
                marker_color=["#2563eb", "#7c3aed", "#0891b2"],
                opacity=0.85,
            )
        )
        fig_bar.update_layout(
            height=260,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#f3f4f6", title="Total tokens"),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ─── Top queries table ───────────────────────────────────────────────────────

st.divider()
st.markdown('<div class="section-title">Recent Query Log</div>', unsafe_allow_html=True)

if total_q > 0:
    display_cols = [c for c in ["created_at", "query", "retrieval_method", "latency_ms", "tokens_used", "model"]
                    if c in df.columns]
    display_df = df[display_cols].head(50).copy()
    if "latency_ms" in display_df.columns:
        display_df["latency_ms"] = display_df["latency_ms"].round(1)
    if "created_at" in display_df.columns:
        display_df["created_at"] = display_df["created_at"].dt.strftime("%Y-%m-%d %H:%M")
    display_df.columns = [c.replace("_", " ").title() for c in display_df.columns]
    st.dataframe(display_df, use_container_width=True, hide_index=True)
else:
    st.info("No queries to display.")

if use_demo:
    st.caption("Showing simulated data. Connect to MongoDB to see real query logs.")
