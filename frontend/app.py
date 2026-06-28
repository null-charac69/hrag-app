"""
frontend/app.py

Entry point for the Hybrid RAG Streamlit application.
Run with:  streamlit run frontend/app.py
"""

import streamlit as st
from utils.api_client import APIClient

# ---------------------------------------------------------------------------
# Page configuration — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Hybrid RAG Pipeline",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com/your-org/hybrid-rag",
        "Report a bug": "https://github.com/your-org/hybrid-rag/issues",
        "About": "# Hybrid RAG Pipeline\nProduction-grade retrieval-augmented generation.",
    },
)

# ---------------------------------------------------------------------------
# Global CSS — dark theme + glassmorphism
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Root tokens ── */
    :root {
        --bg-primary:   #0f1117;
        --bg-secondary: #161b27;
        --bg-card:      rgba(22, 27, 39, 0.85);
        --accent:       #4f8ef7;
        --accent-glow:  rgba(79, 142, 247, 0.25);
        --success:      #00c853;
        --warning:      #ffc107;
        --danger:       #ff5252;
        --text-primary: #e8eaf0;
        --text-muted:   #8892a4;
        --border:       rgba(79, 142, 247, 0.18);
        --radius:       14px;
        --transition:   all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    }

    /* ── Global resets ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
    }
    .stApp {
        background: var(--bg-primary) !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12172b 0%, #0f1117 100%) !important;
        border-right: 1px solid var(--border) !important;
    }
    /* Fix visibility of native Streamlit navigation elements */
    [data-testid="stSidebarNav"] span,
    [data-testid="stSidebarNav"] p,
    [data-testid="stSidebar"] a,
    [data-testid="stSidebar"] a p,
    [data-testid="stSidebar"] a span,
    [data-testid="stSidebar"] .stPageLink p,
    [data-testid="stSidebar"] .stPageLink span {
        color: var(--text-primary) !important;
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--accent) !important;
    }

    /* ── Glassmorphism card ── */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.5rem;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.06);
        transition: var(--transition);
        margin-bottom: 1rem;
    }
    .glass-card:hover {
        border-color: rgba(79, 142, 247, 0.35);
        box-shadow: 0 12px 40px rgba(0,0,0,0.5), 0 0 0 1px rgba(79,142,247,0.12), inset 0 1px 0 rgba(255,255,255,0.08);
        transform: translateY(-2px);
    }

    /* ── Feature card ── */
    .feature-card {
        background: linear-gradient(135deg, rgba(79,142,247,0.08) 0%, rgba(22,27,39,0.95) 100%);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.75rem 1.5rem;
        backdrop-filter: blur(12px);
        transition: var(--transition);
        height: 100%;
    }
    .feature-card:hover {
        border-color: var(--accent);
        box-shadow: 0 0 30px var(--accent-glow);
        transform: translateY(-3px);
    }
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 0.75rem;
        display: block;
    }
    .feature-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--accent);
        margin-bottom: 0.5rem;
    }
    .feature-desc {
        font-size: 0.82rem;
        color: var(--text-muted);
        line-height: 1.55;
    }

    /* ── Status badge ── */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .badge-success { background: rgba(0,200,83,0.15); color: var(--success); border: 1px solid rgba(0,200,83,0.3); }
    .badge-warning { background: rgba(255,193,7,0.15); color: var(--warning); border: 1px solid rgba(255,193,7,0.3); }
    .badge-danger  { background: rgba(255,82,82,0.15);  color: var(--danger);  border: 1px solid rgba(255,82,82,0.3); }
    .badge-info    { background: rgba(79,142,247,0.15); color: var(--accent);  border: 1px solid rgba(79,142,247,0.3); }

    /* ── Hero gradient text ── */
    .hero-title {
        background: linear-gradient(135deg, #ffffff 0%, var(--accent) 60%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 1.15rem;
        color: var(--text-muted);
        margin-top: 0.75rem;
        font-weight: 400;
        max-width: 640px;
    }

    /* ── Step card (quick start) ── */
    .step-card {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        padding: 1rem 1.25rem;
        background: rgba(79,142,247,0.05);
        border: 1px solid var(--border);
        border-radius: 10px;
        margin-bottom: 0.65rem;
        transition: var(--transition);
    }
    .step-card:hover { border-color: var(--accent); background: rgba(79,142,247,0.09); }
    .step-num {
        min-width: 2rem;
        height: 2rem;
        background: linear-gradient(135deg, var(--accent), #7c3aed);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: 700;
        color: white;
        flex-shrink: 0;
    }
    .step-text { font-size: 0.88rem; color: var(--text-muted); padding-top: 0.3rem; }
    .step-text strong { color: var(--text-primary); font-weight: 600; }

    /* ── Sidebar status card ── */
    .status-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.82rem;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.45rem;
        color: var(--text-muted);
    }
    .status-row:last-child { margin-bottom: 0; }
    .status-label { font-weight: 500; }
    .status-dot-ok  { width:8px; height:8px; border-radius:50%; background:var(--success); display:inline-block; box-shadow:0 0 6px var(--success); }
    .status-dot-err { width:8px; height:8px; border-radius:50%; background:var(--danger);  display:inline-block; box-shadow:0 0 6px var(--danger); }

    /* ── Model info ── */
    .model-tag {
        background: rgba(79,142,247,0.1);
        border: 1px solid rgba(79,142,247,0.2);
        border-radius: 6px;
        padding: 0.25rem 0.55rem;
        font-size: 0.73rem;
        font-family: 'Courier New', monospace;
        color: var(--accent);
        word-break: break-all;
    }

    /* ── Streamlit element overrides ── */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent) 0%, #3b6fd4 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1.4rem !important;
        transition: var(--transition) !important;
        box-shadow: 0 2px 12px rgba(79,142,247,0.35) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(79,142,247,0.5) !important;
    }
    div[data-testid="stMetricValue"] { color: var(--text-primary) !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(79,142,247,0.3); border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(79,142,247,0.5); }

    /* ── Animated gradient border for hero ── */
    @keyframes borderGlow {
        0%   { box-shadow: 0 0 20px rgba(79,142,247,0.2); }
        50%  { box-shadow: 0 0 40px rgba(79,142,247,0.4), 0 0 80px rgba(124,58,237,0.15); }
        100% { box-shadow: 0 0 20px rgba(79,142,247,0.2); }
    }
    .hero-wrapper {
        animation: borderGlow 4s ease-in-out infinite;
        border-radius: var(--radius);
    }

    /* ── Divider ── */
    hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    # Logo / title
    st.markdown(
        """
        <div style="text-align:center; padding: 1rem 0 1.5rem;">
            <div style="font-size:3rem; margin-bottom:0.4rem;">🔍</div>
            <div style="font-size:1.25rem; font-weight:800; color:#4f8ef7; letter-spacing:-0.01em;">
                Hybrid RAG
            </div>
            <div style="font-size:0.72rem; color:#8892a4; text-transform:uppercase; letter-spacing:0.1em; margin-top:0.2rem;">
                Production Pipeline
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;color:#8892a4;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;margin-bottom:0.5rem;'>Navigation</div>",
        unsafe_allow_html=True,
    )
    st.page_link("app.py", label="🏠  Home", icon=None)
    st.page_link("pages/1_Upload.py",   label="📤  Upload Documents")
    st.page_link("pages/2_Chat.py",     label="💬  Chat Interface")
    st.page_link("pages/3_Evaluate.py", label="📊  Evaluation")

    st.markdown("---")

    # ── System status ──
    st.markdown(
        "<div style='font-size:0.75rem;color:#8892a4;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;margin-bottom:0.6rem;'>System Status</div>",
        unsafe_allow_html=True,
    )
    health = APIClient.health()
    is_healthy = "error" not in health
    qdrant_ok  = health.get("qdrant_connected", is_healthy)
    doc_count  = health.get("document_count", health.get("num_documents", "—"))

    dot_qdrant = "status-dot-ok" if qdrant_ok else "status-dot-err"
    dot_api    = "status-dot-ok" if is_healthy else "status-dot-err"

    st.markdown(
        f"""
        <div class="status-card">
            <div class="status-row">
                <span class="status-label">API Server</span>
                <span class="{dot_api}"></span>
            </div>
            <div class="status-row">
                <span class="status-label">Qdrant Vector DB</span>
                <span class="{dot_qdrant}"></span>
            </div>
            <div class="status-row">
                <span class="status-label">Documents Indexed</span>
                <span style="color:#e8eaf0;font-weight:600;">{doc_count}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Model info ──
    st.markdown(
        "<div style='font-size:0.75rem;color:#8892a4;text-transform:uppercase;letter-spacing:0.08em;font-weight:600;margin:0.75rem 0 0.6rem;'>Models</div>",
        unsafe_allow_html=True,
    )
    llm_model   = health.get("llm_model",       "gpt-4o-mini")
    embed_model = health.get("embedding_model",  "BAAI/bge-large-en-v1.5")
    rerank_model = health.get("reranker_model",  "BAAI/bge-reranker-large")

    st.markdown(
        f"""
        <div class="status-card">
            <div style="margin-bottom:0.6rem;">
                <div style="font-size:0.7rem;color:#8892a4;margin-bottom:0.2rem;">LLM</div>
                <div class="model-tag">{llm_model}</div>
            </div>
            <div style="margin-bottom:0.6rem;">
                <div style="font-size:0.7rem;color:#8892a4;margin-bottom:0.2rem;">Embeddings</div>
                <div class="model-tag">{embed_model}</div>
            </div>
            <div>
                <div style="font-size:0.7rem;color:#8892a4;margin-bottom:0.2rem;">Reranker</div>
                <div class="model-tag">{rerank_model}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main page — Hero + Features
# ---------------------------------------------------------------------------

# Hero
st.markdown(
    """
    <div class="hero-wrapper glass-card" style="padding:3rem 3rem 2.5rem; margin-bottom:2rem;">
        <div class="hero-title">Hybrid RAG Pipeline</div>
        <div class="hero-sub">
            Enterprise-grade retrieval-augmented generation combining dense vector search,
            BM25 sparse retrieval, cross-encoder reranking, and RAGAS evaluation —
            all in a single production-ready system.
        </div>
        <div style="margin-top:1.5rem; display:flex; gap:0.6rem; flex-wrap:wrap;">
            <span class="badge badge-info">Dense + Sparse Fusion</span>
            <span class="badge badge-success">Cross-Encoder Reranking</span>
            <span class="badge badge-warning">Citation Grounding</span>
            <span class="badge badge-info">RAGAS Evaluation</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Features grid
st.markdown(
    "<h3 style='color:#e8eaf0;font-weight:700;font-size:1.2rem;margin-bottom:1rem;'>⚡ Pipeline Capabilities</h3>",
    unsafe_allow_html=True,
)

features = [
    {
        "icon": "🧠",
        "title": "Dense Vector Search",
        "model": "BGE-large-en-v1.5",
        "desc": "High-dimensional semantic embeddings stored in Qdrant for lightning-fast cosine similarity retrieval.",
    },
    {
        "icon": "🔤",
        "title": "BM25 Sparse Search",
        "model": "RRF Fusion",
        "desc": "Classical keyword matching fused with dense results via Reciprocal Rank Fusion for best-of-both worlds.",
    },
    {
        "icon": "⚖️",
        "title": "Cross-Encoder Reranking",
        "model": "BGE-reranker-large",
        "desc": "Precision re-scoring of retrieved candidates using a full cross-attention reranker before generation.",
    },
    {
        "icon": "📎",
        "title": "Citation Verification",
        "model": "Grounding Score",
        "desc": "Every answer is grounded in source chunks with verifiable citations and a quantified confidence score.",
    },
    {
        "icon": "📊",
        "title": "RAGAS Evaluation",
        "model": "4 Core Metrics",
        "desc": "Automated faithfulness, answer relevancy, context precision & recall measurement on your QA pairs.",
    },
    {
        "icon": "💬",
        "title": "Multi-turn Chat",
        "model": "Session Memory",
        "desc": "Persistent conversational sessions with full chat history and context-aware follow-up questions.",
    },
]

cols = st.columns(3)
for idx, feat in enumerate(features):
    with cols[idx % 3]:
        st.markdown(
            f"""
            <div class="feature-card">
                <span class="feature-icon">{feat['icon']}</span>
                <div class="feature-title">{feat['title']}</div>
                <div style="margin-bottom:0.5rem;">
                    <span class="badge badge-info" style="font-size:0.65rem;">{feat['model']}</span>
                </div>
                <div class="feature-desc">{feat['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    # Add vertical spacing between rows
    if idx == 2:
        st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)

st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
st.markdown("---")

# Quick start guide
st.markdown(
    "<h3 style='color:#e8eaf0;font-weight:700;font-size:1.2rem;margin-bottom:1rem;'>🚀 Quick Start</h3>",
    unsafe_allow_html=True,
)

col_qs1, col_qs2 = st.columns(2)

steps_left = [
    ("1", "<strong>Upload your documents</strong> — PDFs, DOCX, TXT or Markdown files via the Upload page."),
    ("2", "<strong>Wait for ingestion</strong> — chunks are embedded and stored in Qdrant automatically."),
    ("3", "<strong>Chat or Query</strong> — ask questions in natural language; the pipeline retrieves & generates."),
]
steps_right = [
    ("4", "<strong>Review citations</strong> — expand source cards to verify every claim against the source text."),
    ("5", "<strong>Run evaluation</strong> — paste your QA pairs into the Evaluation dashboard for RAGAS metrics."),
    ("6", "<strong>Iterate</strong> — adjust top_k, reranking depth, or swap models for better performance."),
]

with col_qs1:
    for num, text in steps_left:
        st.markdown(
            f"""<div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-text">{text}</div>
                </div>""",
            unsafe_allow_html=True,
        )

with col_qs2:
    for num, text in steps_right:
        st.markdown(
            f"""<div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-text">{text}</div>
                </div>""",
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div style="text-align:center; padding:2rem 0 1rem; color:#8892a4; font-size:0.78rem;">
        Hybrid RAG Pipeline · Built with FastAPI · Qdrant · LangChain · RAGAS
    </div>
    """,
    unsafe_allow_html=True,
)
