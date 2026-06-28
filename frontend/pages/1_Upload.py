"""
frontend/pages/1_Upload.py

Document ingestion page — file upload + URL ingestion + document library.
"""

import time
import streamlit as st
from utils.api_client import APIClient

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Upload Documents · Hybrid RAG",
    page_icon="📤",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Shared CSS (subset — keep in sync with app.py globals)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    :root {
        --bg-primary:#0f1117; --bg-card:rgba(22,27,39,0.85);
        --accent:#4f8ef7; --success:#00c853; --warning:#ffc107; --danger:#ff5252;
        --text-primary:#e8eaf0; --text-muted:#8892a4;
        --border:rgba(79,142,247,0.18); --radius:14px;
        --transition:all 0.25s cubic-bezier(0.4,0,0.2,1);
    }
    html,body,[class*="css"]{font-family:'Inter',sans-serif!important;color:var(--text-primary)!important;}
    .stApp{background:var(--bg-primary)!important;}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#12172b 0%,#0f1117 100%)!important;border-right:1px solid var(--border)!important;}
    [data-testid="stSidebarNav"] span, [data-testid="stSidebarNav"] p, [data-testid="stSidebar"] a, [data-testid="stSidebar"] a p, [data-testid="stSidebar"] a span, [data-testid="stSidebar"] .stPageLink p, [data-testid="stSidebar"] .stPageLink span { color: var(--text-primary) !important; }

    /* ── Glass card ── */
    .glass-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:1.5rem;
                 backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
                 box-shadow:0 8px 32px rgba(0,0,0,0.4),inset 0 1px 0 rgba(255,255,255,0.06);
                 transition:var(--transition);margin-bottom:1rem;}
    .glass-card:hover{border-color:rgba(79,142,247,0.35);transform:translateY(-2px);}

    /* ── Badge ── */
    .badge{display:inline-block;padding:0.2rem 0.7rem;border-radius:999px;font-size:0.72rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;}
    .badge-success{background:rgba(0,200,83,0.15);color:var(--success);border:1px solid rgba(0,200,83,0.3);}
    .badge-warning{background:rgba(255,193,7,0.15);color:var(--warning);border:1px solid rgba(255,193,7,0.3);}
    .badge-danger {background:rgba(255,82,82,0.15); color:var(--danger); border:1px solid rgba(255,82,82,0.3);}
    .badge-info   {background:rgba(79,142,247,0.15);color:var(--accent); border:1px solid rgba(79,142,247,0.3);}
    .badge-pdf    {background:rgba(255,82,82,0.12); color:#ff8a80;       border:1px solid rgba(255,82,82,0.25);}
    .badge-docx   {background:rgba(79,142,247,0.12);color:#82b1ff;       border:1px solid rgba(79,142,247,0.25);}
    .badge-txt    {background:rgba(0,200,83,0.12);  color:#69f0ae;       border:1px solid rgba(0,200,83,0.25);}
    .badge-md     {background:rgba(124,58,237,0.12);color:#b39ddb;       border:1px solid rgba(124,58,237,0.25);}

    /* ── File row ── */
    .file-row{display:flex;align-items:center;justify-content:space-between;padding:0.7rem 1rem;
              border:1px solid var(--border);border-radius:8px;margin-bottom:0.4rem;
              background:rgba(255,255,255,0.02);transition:var(--transition);}
    .file-row:hover{border-color:rgba(79,142,247,0.35);background:rgba(79,142,247,0.04);}
    .file-name{font-size:0.88rem;font-weight:500;color:var(--text-primary);}
    .file-size{font-size:0.75rem;color:var(--text-muted);}

    /* ── Result card ── */
    .result-card{background:linear-gradient(135deg,rgba(0,200,83,0.08) 0%,rgba(22,27,39,0.95) 100%);
                 border:1px solid rgba(0,200,83,0.25);border-radius:var(--radius);padding:1.25rem 1.5rem;margin-bottom:0.8rem;}
    .result-card-err{background:linear-gradient(135deg,rgba(255,82,82,0.08) 0%,rgba(22,27,39,0.95) 100%);
                     border:1px solid rgba(255,82,82,0.25);border-radius:var(--radius);padding:1.25rem 1.5rem;margin-bottom:0.8rem;}
    .result-label{font-size:0.7rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.07em;font-weight:600;}
    .result-value{font-size:1.5rem;font-weight:700;color:var(--text-primary);}
    .result-sub  {font-size:0.8rem;color:var(--text-muted);}

    /* ── Doc table ── */
    .doc-table{width:100%;border-collapse:collapse;font-size:0.83rem;}
    .doc-table th{color:var(--text-muted);font-weight:600;text-transform:uppercase;font-size:0.68rem;letter-spacing:0.07em;
                  padding:0.6rem 0.9rem;border-bottom:1px solid var(--border);text-align:left;}
    .doc-table td{padding:0.65rem 0.9rem;border-bottom:1px solid rgba(255,255,255,0.04);color:var(--text-primary);vertical-align:middle;}
    .doc-table tr:hover td{background:rgba(79,142,247,0.04);}
    .mono{font-family:'Courier New',monospace;font-size:0.78rem;color:var(--accent);}

    /* ── Streamlit overrides ── */
    .stButton>button{background:linear-gradient(135deg,var(--accent) 0%,#3b6fd4 100%)!important;color:white!important;
                     border:none!important;border-radius:8px!important;font-weight:600!important;
                     transition:var(--transition)!important;box-shadow:0 2px 12px rgba(79,142,247,0.35)!important;}
    .stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(79,142,247,0.5)!important;}
    .stTextInput>div>div>input,.stTextArea textarea{background:rgba(22,27,39,0.9)!important;border:1px solid var(--border)!important;
                                                    color:var(--text-primary)!important;border-radius:8px!important;}
    hr{border-color:var(--border)!important;margin:1.5rem 0!important;}
    ::-webkit-scrollbar{width:6px;height:6px;}
    ::-webkit-scrollbar-thumb{background:rgba(79,142,247,0.3);border-radius:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div style="margin-bottom:1.5rem;">
        <h1 style="font-size:1.9rem;font-weight:800;color:#e8eaf0;margin:0;">📤 Upload Documents</h1>
        <p style="color:#8892a4;font-size:0.9rem;margin-top:0.3rem;">
            Ingest PDFs, DOCX, TXT or Markdown files — or scrape any public URL — into the Qdrant vector store.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def _ext_badge(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
    cls = {"pdf": "badge-pdf", "docx": "badge-docx", "txt": "badge-txt", "md": "badge-md"}.get(ext, "badge-info")
    return f'<span class="badge {cls}">{ext.upper()}</span>'


def _render_result(result: dict, filename: str) -> None:
    """Render an ingestion result card."""
    if "error" in result:
        st.markdown(
            f"""<div class="result-card-err">
                    <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.6rem;">
                        <span style="font-size:1.2rem;">❌</span>
                        <span style="font-weight:600;color:#ff5252;">Ingestion failed</span>
                    </div>
                    <div style="font-size:0.8rem;color:#8892a4;">{result['error']}</div>
                </div>""",
            unsafe_allow_html=True,
        )
        return

    chunks      = result.get("chunk_count", result.get("num_chunks", result.get("chunks", "—")))
    duration    = result.get("duration_seconds", result.get("elapsed", "—"))
    source      = result.get("source_file", result.get("source", filename))
    dur_str     = f"{float(duration):.2f}s" if isinstance(duration, (int, float)) else str(duration)

    st.markdown(
        f"""<div class="result-card">
                <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.9rem;">
                    <span style="font-size:1.2rem;">✅</span>
                    <span style="font-weight:600;color:#00c853;">Successfully ingested</span>
                </div>
                <div style="display:flex;gap:2rem;flex-wrap:wrap;">
                    <div>
                        <div class="result-label">Source</div>
                        <div style="font-size:0.9rem;font-weight:500;color:#e8eaf0;max-width:300px;
                                    overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{source}</div>
                    </div>
                    <div>
                        <div class="result-label">Chunks indexed</div>
                        <div class="result-value">{chunks}</div>
                    </div>
                    <div>
                        <div class="result-label">Duration</div>
                        <div class="result-value" style="font-size:1.2rem;">{dur_str}</div>
                    </div>
                </div>
            </div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Tabs: Upload File | Ingest URL
# ---------------------------------------------------------------------------

tab_file, tab_url = st.tabs(["📁  Upload File", "🌐  Ingest URL"])

# ── Tab 1: File upload ────────────────────────────────────────────────────
with tab_file:
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drag & drop files here, or click to browse",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, Markdown",
        key="file_uploader",
    )

    if uploaded_files:
        st.markdown(
            f"<div style='font-size:0.8rem;color:#8892a4;margin:0.6rem 0 0.4rem;'>{len(uploaded_files)} file(s) selected</div>",
            unsafe_allow_html=True,
        )
        for uf in uploaded_files:
            st.markdown(
                f"""<div class="file-row">
                        <div>
                            <div class="file-name">📄 {uf.name}</div>
                            <div class="file-size">{_fmt_size(uf.size)}</div>
                        </div>
                        {_ext_badge(uf.name)}
                    </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        if st.button("🚀  Ingest All Files", key="ingest_files_btn"):
            st.markdown("---")
            progress_bar = st.progress(0, text="Starting ingestion…")
            results_placeholder = st.empty()
            all_results = []

            for i, uf in enumerate(uploaded_files):
                progress_bar.progress(
                    int((i / len(uploaded_files)) * 100),
                    text=f"Ingesting {uf.name} ({i+1}/{len(uploaded_files)})…",
                )
                t0 = time.time()
                result = APIClient.upload_file(uf.getvalue(), uf.name)
                elapsed = time.time() - t0
                if "duration_seconds" not in result and "elapsed" not in result:
                    result["duration_seconds"] = elapsed
                all_results.append((uf.name, result))

            progress_bar.progress(100, text="✅ All files processed!")

            st.markdown(
                f"<h4 style='color:#e8eaf0;font-weight:700;margin:1rem 0 0.6rem;'>Results ({len(all_results)} files)</h4>",
                unsafe_allow_html=True,
            )
            for fname, res in all_results:
                _render_result(res, fname)

    else:
        st.markdown(
            """<div class="glass-card" style="text-align:center;padding:3rem;">
                   <div style="font-size:3rem;margin-bottom:0.75rem;">📂</div>
                   <div style="color:#8892a4;font-size:0.9rem;">
                       No files selected. Upload PDFs, DOCX, TXT or Markdown files to get started.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )

# ── Tab 2: URL ingestion ──────────────────────────────────────────────────
with tab_url:
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    url_input = st.text_input(
        "Web page URL",
        placeholder="https://docs.example.com/page",
        key="url_input",
        help="The page will be scraped and chunked automatically.",
    )

    if st.button("🌐  Ingest URL", key="ingest_url_btn"):
        if not url_input.strip():
            st.warning("Please enter a valid URL first.")
        else:
            with st.spinner(f"Scraping and ingesting `{url_input}`…"):
                t0 = time.time()
                result = APIClient.ingest_url(url_input.strip())
                elapsed = time.time() - t0
                if "duration_seconds" not in result and "elapsed" not in result:
                    result["duration_seconds"] = elapsed
            st.markdown("---")
            _render_result(result, url_input)

    else:
        st.markdown(
            """<div class="glass-card" style="margin-top:0.5rem;">
                   <div style="font-size:0.88rem;color:#8892a4;line-height:1.65;">
                       <strong style="color:#e8eaf0;">Supported sources:</strong><br>
                       Documentation sites, blog posts, Wikipedia articles, GitHub README files, news articles.<br><br>
                       <strong style="color:#e8eaf0;">Limitations:</strong><br>
                       Pages requiring authentication, heavy JavaScript rendering, or behind paywalls may not be fully scraped.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Documents Library
# ---------------------------------------------------------------------------

st.markdown("---")
col_hdr, col_refresh = st.columns([5, 1])
with col_hdr:
    st.markdown(
        "<h3 style='color:#e8eaf0;font-weight:700;font-size:1.15rem;margin:0;'>📚 Documents Library</h3>",
        unsafe_allow_html=True,
    )
with col_refresh:
    refresh_clicked = st.button("🔄 Refresh", key="refresh_docs")

# Fetch document list
if "docs_list" not in st.session_state or refresh_clicked:
    with st.spinner("Loading documents…"):
        st.session_state.docs_list = APIClient.list_documents()

docs = st.session_state.get("docs_list", [])

if not docs or (len(docs) == 1 and "error" in docs[0]):
    error_msg = docs[0].get("error", "") if docs else ""
    if error_msg:
        st.markdown(
            f"""<div class="result-card-err">
                    <strong>Failed to load documents</strong><br>
                    <span style="font-size:0.8rem;color:#8892a4;">{error_msg}</span>
                </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """<div class="glass-card" style="text-align:center;padding:2.5rem;">
                   <div style="font-size:2.5rem;margin-bottom:0.6rem;">📭</div>
                   <div style="color:#8892a4;font-size:0.9rem;">
                       No documents ingested yet. Upload files or ingest a URL above to get started.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        f"<div style='font-size:0.8rem;color:#8892a4;margin-bottom:0.75rem;'>{len(docs)} document(s) in the library</div>",
        unsafe_allow_html=True,
    )

    # Table header
    st.markdown(
        """<table class="doc-table">
               <thead>
                 <tr>
                   <th>Source</th>
                   <th>Doc ID</th>
                   <th>Chunks</th>
                   <th>Type</th>
                   <th>Action</th>
                 </tr>
               </thead>
           </table>""",
        unsafe_allow_html=True,
    )

    for doc in docs:
        source     = doc.get("source_file", doc.get("source", doc.get("filename", "—")))
        doc_id     = doc.get("doc_id", doc.get("id", ""))
        chunk_cnt  = doc.get("chunk_count", doc.get("num_chunks", "—"))
        short_id   = doc_id[:8] if doc_id else "—"
        ext        = source.rsplit(".", 1)[-1].lower() if "." in source else "url"
        badge      = _ext_badge(source)

        col_src, col_id, col_chunks, col_type, col_del = st.columns([3, 1.5, 1, 1, 0.8])
        with col_src:
            st.markdown(
                f"<div style='font-size:0.85rem;font-weight:500;color:#e8eaf0;padding:0.4rem 0;'>{source}</div>",
                unsafe_allow_html=True,
            )
        with col_id:
            st.markdown(
                f"<div class='mono' style='padding:0.4rem 0;'>{short_id}…</div>",
                unsafe_allow_html=True,
            )
        with col_chunks:
            st.markdown(
                f"<div style='font-size:0.85rem;color:#e8eaf0;padding:0.4rem 0;text-align:center;'>{chunk_cnt}</div>",
                unsafe_allow_html=True,
            )
        with col_type:
            st.markdown(
                f"<div style='padding:0.4rem 0;'>{badge}</div>",
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button("🗑️", key=f"del_{doc_id}", help=f"Delete {source}"):
                success = APIClient.delete_document(doc_id)
                if success:
                    st.success(f"Deleted `{source}`")
                    # Refresh list
                    st.session_state.docs_list = APIClient.list_documents()
                    st.rerun()
                else:
                    st.error("Deletion failed — check backend logs.")
