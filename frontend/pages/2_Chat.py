"""
frontend/pages/2_Chat.py

Multi-turn conversational RAG chat interface.
"""

import uuid
import streamlit as st
from utils.api_client import APIClient

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Chat · Hybrid RAG",
    page_icon="💬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Shared CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    :root{
        --bg-primary:#0f1117;--bg-card:rgba(22,27,39,0.85);
        --accent:#4f8ef7;--success:#00c853;--warning:#ffc107;--danger:#ff5252;
        --text-primary:#e8eaf0;--text-muted:#8892a4;
        --border:rgba(79,142,247,0.18);--radius:14px;
        --transition:all 0.25s cubic-bezier(0.4,0,0.2,1);
    }
    html,body,[class*="css"]{font-family:'Inter',sans-serif!important;color:var(--text-primary)!important;}
    .stApp{background:var(--bg-primary)!important;}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#12172b 0%,#0f1117 100%)!important;
                               border-right:1px solid var(--border)!important;}
    [data-testid="stSidebarNav"] span, [data-testid="stSidebarNav"] p, [data-testid="stSidebar"] a, [data-testid="stSidebar"] a p, [data-testid="stSidebar"] a span, [data-testid="stSidebar"] .stPageLink p, [data-testid="stSidebar"] .stPageLink span { color: var(--text-primary) !important; }

    /* ── Glass card ── */
    .glass-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);
                padding:1.25rem;backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
                box-shadow:0 8px 32px rgba(0,0,0,0.4),inset 0 1px 0 rgba(255,255,255,0.06);
                transition:var(--transition);margin-bottom:0.75rem;}
    .glass-card:hover{border-color:rgba(79,142,247,0.35);}

    /* ── Citation chip ── */
    .citation-chip{display:inline-block;background:rgba(79,142,247,0.15);border:1px solid rgba(79,142,247,0.35);
                   color:var(--accent);border-radius:4px;font-size:0.68rem;font-weight:700;
                   padding:0.1rem 0.45rem;margin:0 0.2rem 0.2rem 0;cursor:default;
                   letter-spacing:0.03em;vertical-align:middle;transition:var(--transition);}
    .citation-chip:hover{background:rgba(79,142,247,0.25);}

    /* ── Grounding bar container ── */
    .grounding-row{display:flex;align-items:center;gap:0.75rem;margin-top:0.5rem;}
    .grounding-label{font-size:0.7rem;color:var(--text-muted);font-weight:600;white-space:nowrap;}
    .grounding-bar-bg{flex:1;height:4px;background:rgba(255,255,255,0.08);border-radius:2px;overflow:hidden;}
    .grounding-bar-fill{height:100%;border-radius:2px;transition:width 0.6s ease;}
    .grounding-pct{font-size:0.72rem;font-weight:700;white-space:nowrap;}

    /* ── Source card ── */
    .source-card{background:rgba(22,27,39,0.9);border:1px solid var(--border);border-radius:10px;
                 padding:0.9rem 1rem;margin-bottom:0.6rem;transition:var(--transition);}
    .source-card:hover{border-color:rgba(79,142,247,0.35);background:rgba(79,142,247,0.04);}
    .source-title{font-size:0.8rem;font-weight:600;color:var(--accent);margin-bottom:0.3rem;
                  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .source-meta {font-size:0.7rem;color:var(--text-muted);margin-bottom:0.45rem;}
    .source-preview{font-size:0.76rem;color:#b0b8c8;line-height:1.55;
                    display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden;}

    /* ── Badge ── */
    .badge{display:inline-block;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.68rem;font-weight:600;
           letter-spacing:0.04em;text-transform:uppercase;}
    .badge-success{background:rgba(0,200,83,0.15);color:var(--success);border:1px solid rgba(0,200,83,0.3);}
    .badge-warning{background:rgba(255,193,7,0.15);color:var(--warning);border:1px solid rgba(255,193,7,0.3);}
    .badge-danger {background:rgba(255,82,82,0.15); color:var(--danger); border:1px solid rgba(255,82,82,0.3);}
    .badge-info   {background:rgba(79,142,247,0.15);color:var(--accent); border:1px solid rgba(79,142,247,0.3);}

    /* ── Session info pill ── */
    .session-pill{background:rgba(79,142,247,0.1);border:1px solid rgba(79,142,247,0.2);border-radius:6px;
                  padding:0.3rem 0.65rem;font-size:0.72rem;font-family:'Courier New',monospace;
                  color:var(--accent);word-break:break-all;}

    /* ── Buttons ── */
    .stButton>button{background:linear-gradient(135deg,var(--accent) 0%,#3b6fd4 100%)!important;color:white!important;
                     border:none!important;border-radius:8px!important;font-weight:600!important;
                     transition:var(--transition)!important;box-shadow:0 2px 12px rgba(79,142,247,0.35)!important;}
    .stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(79,142,247,0.5)!important;}

    /* ── Chat messages ── */
    [data-testid="stChatMessage"]{background:rgba(22,27,39,0.6)!important;border-radius:12px!important;
                                   border:1px solid var(--border)!important;margin-bottom:0.5rem!important;}

    /* ── Typing indicator animation ── */
    @keyframes typingBounce{0%,80%,100%{transform:translateY(0)}40%{transform:translateY(-6px)}}
    .typing-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--accent);
                margin:0 2px;animation:typingBounce 1.2s infinite ease-in-out;}
    .typing-dot:nth-child(2){animation-delay:0.15s;}
    .typing-dot:nth-child(3){animation-delay:0.3s;}
    .typing-indicator{display:flex;align-items:center;gap:4px;padding:0.4rem 0;}

    hr{border-color:var(--border)!important;margin:1rem 0!important;}
    ::-webkit-scrollbar{width:6px;height:6px;}
    ::-webkit-scrollbar-thumb{background:rgba(79,142,247,0.3);border-radius:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []            # [{role, content, sources, grounding_score}]
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

# ---------------------------------------------------------------------------
# Sidebar — session controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """<div style="text-align:center;padding:1rem 0 1.5rem;">
               <div style="font-size:2.5rem;margin-bottom:0.3rem;">💬</div>
               <div style="font-size:1.1rem;font-weight:800;color:#4f8ef7;">Chat Interface</div>
               <div style="font-size:0.7rem;color:#8892a4;text-transform:uppercase;letter-spacing:0.1em;margin-top:0.2rem;">
                   Conversational RAG
               </div>
           </div>""",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # New session
    if st.button("✨  New Session", key="new_session_btn"):
        st.session_state.session_id = None
        st.session_state.messages   = []
        st.session_state.last_sources = []
        st.rerun()

    # Session ID display
    sid = st.session_state.session_id
    st.markdown(
        f"""<div style="margin:0.75rem 0 0.5rem;font-size:0.75rem;color:#8892a4;font-weight:600;
                        text-transform:uppercase;letter-spacing:0.07em;">Active Session</div>
            <div class="session-pill">{sid[:18] + '…' if sid and len(sid)>18 else (sid or 'Not started yet')}</div>""",
        unsafe_allow_html=True,
    )

    # Clear conversation
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("🗑️  Clear conversation", key="clear_chat_btn"):
        if sid:
            APIClient.delete_session(sid)
        st.session_state.session_id  = None
        st.session_state.messages    = []
        st.session_state.last_sources = []
        st.rerun()

    st.markdown("---")

    # Top-k slider
    top_k = st.slider(
        "Chunks to retrieve (top_k)",
        min_value=3, max_value=20, value=10, step=1,
        key="top_k_slider",
        help="Number of document chunks retrieved before reranking.",
    )

    st.markdown("---")
    st.markdown(
        """<div style="font-size:0.75rem;color:#8892a4;line-height:1.6;">
               <strong style="color:#e8eaf0;">Tips:</strong><br>
               • Ask follow-up questions naturally.<br>
               • Check the Sources panel to verify answers.<br>
               • Green grounding bar = well-cited answer.
           </div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Layout: chat column + sources panel
# ---------------------------------------------------------------------------

col_chat, col_sources = st.columns([3, 1], gap="large")

# ---------------------------------------------------------------------------
# Sources panel (right)
# ---------------------------------------------------------------------------

with col_sources:
    st.markdown(
        "<h4 style='color:#e8eaf0;font-weight:700;font-size:1rem;margin-bottom:0.75rem;'>📎 Sources</h4>",
        unsafe_allow_html=True,
    )
    sources = st.session_state.last_sources

    if not sources:
        st.markdown(
            """<div style="color:#8892a4;font-size:0.8rem;text-align:center;padding:2rem 0;
                           border:1px dashed rgba(79,142,247,0.2);border-radius:10px;">
                   Ask a question to see<br>retrieved sources here.
               </div>""",
            unsafe_allow_html=True,
        )
    else:
        for i, src in enumerate(sources):
            src_file    = src.get("source_file", src.get("source", f"Source {i+1}"))
            page_num    = src.get("page", src.get("page_number", "—"))
            score       = src.get("score", src.get("rerank_score", src.get("relevance_score", None)))
            chunk_text  = src.get("text", src.get("content", src.get("chunk_text", "")))

            # Confidence badge
            if score is not None:
                pct = float(score) * 100 if float(score) <= 1 else float(score)
                if pct >= 70:
                    badge_cls, badge_lbl = "badge-success", f"{pct:.0f}%"
                elif pct >= 40:
                    badge_cls, badge_lbl = "badge-warning", f"{pct:.0f}%"
                else:
                    badge_cls, badge_lbl = "badge-danger",  f"{pct:.0f}%"
                conf_html = f'<span class="badge {badge_cls}">{badge_lbl}</span>'
            else:
                conf_html = ""

            short_file = src_file.split("/")[-1] if "/" in src_file else src_file
            if len(short_file) > 28:
                short_file = short_file[:25] + "…"

            with st.expander(f"[{i+1}] {short_file}", expanded=(i == 0)):
                st.markdown(
                    f"""<div class="source-meta">
                            Page: <strong style="color:#e8eaf0;">{page_num}</strong>
                            &nbsp;&nbsp;{conf_html}
                        </div>
                        <div class="source-preview">{chunk_text[:400] + ('…' if len(chunk_text) > 400 else '')}</div>""",
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------------------------
# Chat column (left)
# ---------------------------------------------------------------------------

with col_chat:
    st.markdown(
        """<div style="margin-bottom:1rem;">
               <h1 style="font-size:1.8rem;font-weight:800;color:#e8eaf0;margin:0;">💬 Chat with Documents</h1>
               <p style="color:#8892a4;font-size:0.88rem;margin-top:0.25rem;">
                   Ask anything about your ingested documents. The pipeline retrieves, reranks, and generates with citations.
               </p>
           </div>""",
        unsafe_allow_html=True,
    )

    # ── Empty state ──
    health = APIClient.health()
    doc_count = health.get("document_count", health.get("num_documents", None))
    if doc_count == 0 or doc_count == "0":
        st.markdown(
            """<div class="glass-card" style="text-align:center;padding:3rem;">
                   <div style="font-size:3rem;margin-bottom:0.75rem;">📭</div>
                   <div style="font-weight:600;color:#e8eaf0;margin-bottom:0.5rem;">No documents ingested yet</div>
                   <div style="color:#8892a4;font-size:0.85rem;">
                       Head over to the <strong style="color:#4f8ef7;">📤 Upload</strong> page to add documents,
                       then come back to chat.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )
        st.stop()

    # ── Render existing messages ──
    for msg in st.session_state.messages:
        role    = msg["role"]
        content = msg["content"]
        sources = msg.get("sources", [])
        gscore  = msg.get("grounding_score", None)

        with st.chat_message(role, avatar="👤" if role == "user" else "🤖"):
            if role == "user":
                st.write(content)
            else:
                st.write(content)

                # Citation chips
                if sources:
                    chips_html = "".join(
                        [f'<span class="citation-chip">[SOURCE_{i+1}]</span>'
                         for i in range(len(sources))]
                    )
                    st.markdown(
                        f'<div style="margin-top:0.4rem;">{chips_html}</div>',
                        unsafe_allow_html=True,
                    )

                # Grounding score bar
                if gscore is not None:
                    pct = float(gscore) * 100 if float(gscore) <= 1 else float(gscore)
                    if pct >= 70:
                        bar_color = "#00c853"
                    elif pct >= 40:
                        bar_color = "#ffc107"
                    else:
                        bar_color = "#ff5252"
                    st.markdown(
                        f"""<div class="grounding-row">
                                <span class="grounding-label">Grounding</span>
                                <div class="grounding-bar-bg">
                                    <div class="grounding-bar-fill"
                                         style="width:{pct:.1f}%;background:{bar_color};"></div>
                                </div>
                                <span class="grounding-pct" style="color:{bar_color};">{pct:.0f}%</span>
                            </div>""",
                        unsafe_allow_html=True,
                    )

    # ── Chat input ──
    user_input = st.chat_input(
        "Ask a question about your documents…",
        key="chat_input",
    )

    if user_input:
        # Append user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })
        with st.chat_message("user", avatar="👤"):
            st.write(user_input)

        # Typing indicator
        with st.chat_message("assistant", avatar="🤖"):
            typing_placeholder = st.empty()
            typing_placeholder.markdown(
                """<div class="typing-indicator">
                       <span class="typing-dot"></span>
                       <span class="typing-dot"></span>
                       <span class="typing-dot"></span>
                   </div>""",
                unsafe_allow_html=True,
            )

            # Call backend
            response = APIClient.chat(
                message=user_input,
                session_id=st.session_state.session_id,
                top_k=top_k,
            )
            typing_placeholder.empty()

            if "error" in response:
                answer   = f"⚠️ Backend error: {response['error']}"
                sources  = []
                gscore   = None
            else:
                answer   = response.get("answer", response.get("response", response.get("content", "No answer returned.")))
                sources  = response.get("sources", response.get("contexts", []))
                gscore   = response.get("grounding_score", response.get("grounding", None))
                new_sid  = response.get("session_id")
                if new_sid:
                    st.session_state.session_id = new_sid

            st.write(answer)

            # Citation chips
            if sources:
                chips_html = "".join(
                    [f'<span class="citation-chip">[SOURCE_{i+1}]</span>'
                     for i in range(len(sources))]
                )
                st.markdown(
                    f'<div style="margin-top:0.4rem;">{chips_html}</div>',
                    unsafe_allow_html=True,
                )

            # Grounding bar
            if gscore is not None:
                pct = float(gscore) * 100 if float(gscore) <= 1 else float(gscore)
                bar_color = "#00c853" if pct >= 70 else ("#ffc107" if pct >= 40 else "#ff5252")
                st.markdown(
                    f"""<div class="grounding-row">
                            <span class="grounding-label">Grounding</span>
                            <div class="grounding-bar-bg">
                                <div class="grounding-bar-fill"
                                     style="width:{pct:.1f}%;background:{bar_color};"></div>
                            </div>
                            <span class="grounding-pct" style="color:{bar_color};">{pct:.0f}%</span>
                        </div>""",
                    unsafe_allow_html=True,
                )

        # Persist to session state
        st.session_state.messages.append({
            "role":            "assistant",
            "content":         answer,
            "sources":         sources,
            "grounding_score": gscore,
        })
        st.session_state.last_sources = sources

        # Force a rerun so the sources panel refreshes immediately
        st.rerun()
