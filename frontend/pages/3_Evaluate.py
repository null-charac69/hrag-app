"""
frontend/pages/3_Evaluate.py

RAGAS evaluation dashboard — run evaluation and explore metric definitions.
"""

import json
import streamlit as st
from utils.api_client import APIClient

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Evaluation · Hybrid RAG",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# CSS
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
                padding:1.5rem;backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
                box-shadow:0 8px 32px rgba(0,0,0,0.4),inset 0 1px 0 rgba(255,255,255,0.06);
                transition:var(--transition);margin-bottom:1rem;}

    /* ── Metric card ── */
    .metric-card{border-radius:var(--radius);padding:1.6rem 1.4rem;backdrop-filter:blur(12px);
                 -webkit-backdrop-filter:blur(12px);transition:var(--transition);height:100%;}
    .metric-card:hover{transform:translateY(-3px);}
    .metric-card-green {background:linear-gradient(135deg,rgba(0,200,83,0.12)  0%,rgba(22,27,39,0.95) 100%);
                         border:1px solid rgba(0,200,83,0.3);}
    .metric-card-yellow{background:linear-gradient(135deg,rgba(255,193,7,0.12) 0%,rgba(22,27,39,0.95) 100%);
                         border:1px solid rgba(255,193,7,0.3);}
    .metric-card-red   {background:linear-gradient(135deg,rgba(255,82,82,0.12) 0%,rgba(22,27,39,0.95) 100%);
                         border:1px solid rgba(255,82,82,0.3);}
    .metric-card-grey  {background:rgba(22,27,39,0.8);border:1px solid var(--border);}

    .metric-name  {font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:0.07em;
                   color:var(--text-muted);margin-bottom:0.6rem;}
    .metric-score {font-size:3rem;font-weight:800;line-height:1;margin-bottom:0.4rem;}
    .metric-score-green {color:#00c853;}
    .metric-score-yellow{color:#ffc107;}
    .metric-score-red   {color:#ff5252;}
    .metric-score-grey  {color:var(--text-muted);}
    .metric-interp{font-size:0.78rem;color:var(--text-muted);line-height:1.5;margin-top:0.5rem;}

    /* ── Guide table ── */
    .guide-table{width:100%;border-collapse:collapse;font-size:0.83rem;}
    .guide-table th{color:var(--text-muted);font-weight:600;text-transform:uppercase;font-size:0.68rem;
                    letter-spacing:0.07em;padding:0.65rem 0.9rem;border-bottom:1px solid var(--border);text-align:left;}
    .guide-table td{padding:0.75rem 0.9rem;border-bottom:1px solid rgba(255,255,255,0.04);
                    color:var(--text-primary);vertical-align:top;line-height:1.5;}
    .guide-table tr:hover td{background:rgba(79,142,247,0.04);}

    /* ── Badge ── */
    .badge{display:inline-block;padding:0.2rem 0.65rem;border-radius:999px;font-size:0.7rem;font-weight:600;letter-spacing:0.04em;}
    .badge-success{background:rgba(0,200,83,0.15);color:var(--success);border:1px solid rgba(0,200,83,0.3);}
    .badge-warning{background:rgba(255,193,7,0.15);color:var(--warning);border:1px solid rgba(255,193,7,0.3);}
    .badge-danger {background:rgba(255,82,82,0.15); color:var(--danger); border:1px solid rgba(255,82,82,0.3);}
    .badge-info   {background:rgba(79,142,247,0.15);color:var(--accent); border:1px solid rgba(79,142,247,0.3);}

    /* ── Section header ── */
    .section-header{font-size:1.1rem;font-weight:700;color:#e8eaf0;margin:1rem 0 0.75rem;}

    /* ── Tip box ── */
    .tip-box{background:rgba(79,142,247,0.06);border-left:3px solid var(--accent);
             border-radius:0 8px 8px 0;padding:0.75rem 1rem;margin:0.5rem 0 1rem;font-size:0.82rem;color:var(--text-muted);}

    /* ── Buttons ── */
    .stButton>button{background:linear-gradient(135deg,var(--accent) 0%,#3b6fd4 100%)!important;color:white!important;
                     border:none!important;border-radius:8px!important;font-weight:600!important;
                     transition:var(--transition)!important;box-shadow:0 2px 12px rgba(79,142,247,0.35)!important;}
    .stButton>button:hover{transform:translateY(-1px)!important;box-shadow:0 6px 20px rgba(79,142,247,0.5)!important;}
    .stTextArea textarea{background:rgba(22,27,39,0.9)!important;border:1px solid var(--border)!important;
                         color:var(--text-primary)!important;border-radius:8px!important;font-family:monospace!important;}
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
    """<div style="margin-bottom:1.5rem;">
           <h1 style="font-size:1.9rem;font-weight:800;color:#e8eaf0;margin:0;">📊 Evaluation Dashboard</h1>
           <p style="color:#8892a4;font-size:0.9rem;margin-top:0.3rem;">
               Run RAGAS metrics on your QA pairs and explore how each metric is defined.
           </p>
       </div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_JSON = json.dumps(
    [
        {
            "question": "What is the capital of France?",
            "answer":   "The capital of France is Paris.",
            "contexts": [
                "France is a country in Western Europe. Its capital city is Paris, which is also the largest city."
            ],
            "ground_truth": "Paris is the capital of France.",
        },
        {
            "question": "What does RAG stand for?",
            "answer":   "RAG stands for Retrieval-Augmented Generation.",
            "contexts": [
                "Retrieval-Augmented Generation (RAG) is a technique that combines a retrieval system "
                "with a language model to produce grounded answers."
            ],
            "ground_truth": "RAG stands for Retrieval-Augmented Generation.",
        },
    ],
    indent=2,
)

METRIC_DEFS = [
    {
        "name":    "Faithfulness",
        "key":     "faithfulness",
        "emoji":   "🎯",
        "what":    "Measures whether every claim in the generated answer can be inferred from the retrieved contexts.",
        "target":  "≥ 0.80",
        "improve": "Use more relevant chunks; reduce hallucination with lower temperature; add system prompt grounding instructions.",
    },
    {
        "name":    "Answer Relevancy",
        "key":     "answer_relevancy",
        "emoji":   "✅",
        "what":    "Measures how well the generated answer addresses the original question (regardless of factual accuracy).",
        "target":  "≥ 0.80",
        "improve": "Fine-tune the prompt to stay on-topic; ensure the retrieved context actually covers the question.",
    },
    {
        "name":    "Context Precision",
        "key":     "context_precision",
        "emoji":   "🎯",
        "what":    "Measures what fraction of retrieved contexts are actually relevant to answer the question (precision of retrieval).",
        "target":  "≥ 0.75",
        "improve": "Increase reranking depth; tune BM25/dense fusion weights; use a finer-grained chunking strategy.",
    },
    {
        "name":    "Context Recall",
        "key":     "context_recall",
        "emoji":   "📡",
        "what":    "Measures how much of the ground-truth answer's evidence is covered by the retrieved contexts (recall of retrieval).",
        "target":  "≥ 0.75",
        "improve": "Increase top_k; lower similarity threshold; add hybrid retrieval to catch lexically-matched passages.",
    },
]


def _score_style(score: float | None) -> tuple[str, str, str]:
    """Return (card_class, score_class, interpretation) for a metric score."""
    if score is None:
        return "metric-card-grey", "metric-score-grey", "Not evaluated yet."
    if score >= 0.8:
        return (
            "metric-card-green", "metric-score-green",
            "Excellent — the system is performing well on this metric.",
        )
    if score >= 0.5:
        return (
            "metric-card-yellow", "metric-score-yellow",
            "Moderate — there is room for improvement. See the Metrics Guide tab.",
        )
    return (
        "metric-card-red", "metric-score-red",
        "Needs attention — consider tuning retrieval or generation parameters.",
    )


def _render_metric_cards(scores: dict) -> None:
    cols = st.columns(4)
    for i, defn in enumerate(METRIC_DEFS):
        raw   = scores.get(defn["key"])
        score = float(raw) if raw is not None else None
        card_cls, score_cls, interp = _score_style(score)
        score_str = f"{score:.2f}" if score is not None else "—"

        with cols[i]:
            st.markdown(
                f"""<div class="metric-card {card_cls}">
                        <div class="metric-name">{defn['emoji']} {defn['name']}</div>
                        <div class="metric-score {score_cls}">{score_str}</div>
                        <div style="height:3px;background:rgba(255,255,255,0.06);border-radius:2px;margin:0.5rem 0;">
                            {'<div style="height:100%;background:currentColor;border-radius:2px;width:' + str(round((score or 0)*100)) + '%;"></div>' if score is not None else ''}
                        </div>
                        <div class="metric-interp">{interp}</div>
                    </div>""",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_run, tab_guide = st.tabs(["🚀  Run Evaluation", "📖  Metrics Guide"])

# ── Tab 1: Run Evaluation ─────────────────────────────────────────────────
with tab_run:
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='section-header'>Input Evaluation Samples</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class="tip-box">
               Each sample must be a JSON object with the keys:
               <code>question</code>, <code>answer</code>, <code>contexts</code> (array of strings), and optionally
               <code>ground_truth</code>.
           </div>""",
        unsafe_allow_html=True,
    )

    input_method = st.radio(
        "Input method",
        ["Paste JSON", "Upload JSONL file"],
        horizontal=True,
        key="eval_input_method",
        label_visibility="collapsed",
    )

    samples: list[dict] | None = None
    parse_error: str | None    = None

    if input_method == "Paste JSON":
        json_text = st.text_area(
            "Paste JSON array of evaluation samples",
            value=_SAMPLE_JSON,
            height=300,
            key="eval_json_text",
            help="Must be a valid JSON array.",
            label_visibility="collapsed",
        )
        try:
            samples = json.loads(json_text)
            if not isinstance(samples, list):
                parse_error = "JSON must be an array (list) of sample objects."
                samples = None
        except json.JSONDecodeError as e:
            parse_error = f"JSON parse error: {e}"

    else:  # JSONL upload
        uploaded_jsonl = st.file_uploader(
            "Upload JSONL file (one JSON object per line)",
            type=["jsonl", "json"],
            key="eval_file_upload",
        )
        if uploaded_jsonl:
            raw_lines = uploaded_jsonl.getvalue().decode("utf-8").strip().splitlines()
            parsed = []
            for idx, line in enumerate(raw_lines, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    parsed.append(obj)
                except json.JSONDecodeError as e:
                    parse_error = f"Line {idx}: {e}"
                    break
            if not parse_error:
                # Also accept a single JSON array in a .jsonl file
                if len(parsed) == 1 and isinstance(parsed[0], list):
                    parsed = parsed[0]
                samples = parsed

    # Validation feedback
    if parse_error:
        st.markdown(
            f"""<div style="background:rgba(255,82,82,0.08);border:1px solid rgba(255,82,82,0.3);
                            border-radius:8px;padding:0.75rem 1rem;font-size:0.82rem;color:#ff8a80;margin-bottom:0.5rem;">
                    ⚠️ {parse_error}
                </div>""",
            unsafe_allow_html=True,
        )
    elif samples is not None:
        st.markdown(
            f"""<div style="background:rgba(0,200,83,0.07);border:1px solid rgba(0,200,83,0.25);
                            border-radius:8px;padding:0.6rem 1rem;font-size:0.8rem;color:#69f0ae;margin-bottom:0.5rem;">
                    ✅ {len(samples)} sample(s) loaded and ready for evaluation.
                </div>""",
            unsafe_allow_html=True,
        )

    # Run button
    run_disabled = samples is None or len(samples) == 0 or parse_error is not None
    col_btn, col_info = st.columns([2, 5])
    with col_btn:
        run_clicked = st.button(
            "▶  Run RAGAS Evaluation",
            key="run_eval_btn",
            disabled=run_disabled,
        )

    if run_clicked and samples:
        st.markdown("---")
        with st.spinner(f"Running RAGAS evaluation on {len(samples)} sample(s)… this may take a minute."):
            result = APIClient.evaluate(samples)

        if "error" in result:
            st.error(f"Evaluation failed: {result['error']}")
        else:
            scores_raw = result.get("scores", result.get("metrics", result))

            st.markdown(
                "<div class='section-header'>📈 Results</div>",
                unsafe_allow_html=True,
            )
            _render_metric_cards(scores_raw)

            # Additional metrics if present
            extra_keys = {k: v for k, v in scores_raw.items()
                          if k not in {d["key"] for d in METRIC_DEFS} and isinstance(v, (int, float))}
            if extra_keys:
                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='section-header' style='font-size:0.95rem;'>Additional Metrics</div>",
                    unsafe_allow_html=True,
                )
                extra_cols = st.columns(min(len(extra_keys), 4))
                for j, (key, val) in enumerate(extra_keys.items()):
                    with extra_cols[j % 4]:
                        st.metric(
                            label=key.replace("_", " ").title(),
                            value=f"{float(val):.4f}",
                        )

            # Raw JSON expander
            with st.expander("🔍 Raw JSON response"):
                st.json(result)

    else:
        # Placeholder metric cards (empty state)
        if not run_clicked:
            st.markdown("---")
            st.markdown(
                "<div class='section-header'>📈 Results will appear here</div>",
                unsafe_allow_html=True,
            )
            _render_metric_cards({})

# ── Tab 2: Metrics Guide ──────────────────────────────────────────────────
with tab_guide:
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # ── RAGAS metrics ──
    st.markdown(
        "<div class='section-header'>📐 RAGAS Metrics Reference</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class="tip-box">
               RAGAS (Retrieval-Augmented Generation Assessment) provides a suite of reference-free metrics
               that evaluate both the retrieval and generation components of a RAG pipeline.
           </div>""",
        unsafe_allow_html=True,
    )

    guide_rows = "".join(
        f"""<tr>
                <td><strong>{d['emoji']} {d['name']}</strong></td>
                <td>{d['what']}</td>
                <td><span class="badge badge-success">{d['target']}</span></td>
                <td>{d['improve']}</td>
            </tr>"""
        for d in METRIC_DEFS
    )
    st.markdown(
        f"""<div class="glass-card" style="padding:0;overflow:hidden;">
                <table class="guide-table">
                    <thead>
                        <tr>
                            <th style="width:16%;">Metric</th>
                            <th style="width:32%;">What it measures</th>
                            <th style="width:13%;">Target score</th>
                            <th>How to improve</th>
                        </tr>
                    </thead>
                    <tbody>{guide_rows}</tbody>
                </table>
            </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # ── Ranking metrics ──
    st.markdown(
        "<div class='section-header'>📊 Retrieval Ranking Metrics</div>",
        unsafe_allow_html=True,
    )

    col_mrr, col_ndcg = st.columns(2)

    with col_mrr:
        st.markdown(
            """<div class="glass-card">
                   <div style="font-size:1rem;font-weight:700;color:#4f8ef7;margin-bottom:0.6rem;">
                       MRR — Mean Reciprocal Rank
                   </div>
                   <div style="font-size:0.82rem;color:#8892a4;line-height:1.65;">
                       <strong style="color:#e8eaf0;">Formula:</strong>
                       MRR = (1/Q) × Σ (1 / rank<sub>i</sub>)<br><br>
                       <strong style="color:#e8eaf0;">What it tells you:</strong><br>
                       How quickly the first relevant document appears in the ranked list.
                       A score of 1.0 means the correct answer is always ranked first.
                       A score of 0.5 means it is on average ranked second.<br><br>
                       <strong style="color:#e8eaf0;">Target:</strong>
                       <span class="badge badge-success">≥ 0.70</span><br><br>
                       <strong style="color:#e8eaf0;">How to improve:</strong><br>
                       Use a cross-encoder reranker to push highly relevant chunks to the top.
                       Increasing top_k gives the reranker more candidates to work with.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )

    with col_ndcg:
        st.markdown(
            """<div class="glass-card">
                   <div style="font-size:1rem;font-weight:700;color:#4f8ef7;margin-bottom:0.6rem;">
                       NDCG — Normalized Discounted Cumulative Gain
                   </div>
                   <div style="font-size:0.82rem;color:#8892a4;line-height:1.65;">
                       <strong style="color:#e8eaf0;">Formula:</strong>
                       NDCG@k = DCG@k / IDCG@k<br><br>
                       <strong style="color:#e8eaf0;">What it tells you:</strong><br>
                       How well the retrieved list is ordered — highly relevant documents
                       should appear near the top. Unlike MRR, NDCG considers all
                       retrieved documents and their graded relevance.<br><br>
                       <strong style="color:#e8eaf0;">Target:</strong>
                       <span class="badge badge-success">≥ 0.75</span><br><br>
                       <strong style="color:#e8eaf0;">How to improve:</strong><br>
                       Tune RRF fusion weights between dense and sparse results.
                       Improve chunking granularity so the most relevant passage
                       is not buried inside a large chunk.
                   </div>
               </div>""",
            unsafe_allow_html=True,
        )

    # ── Interpretation guide ──
    st.markdown(
        "<div class='section-header'>🎨 Score Interpretation Key</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class="glass-card" style="padding:1.25rem 1.5rem;">
               <div style="display:flex;gap:2rem;flex-wrap:wrap;">
                   <div style="display:flex;align-items:center;gap:0.5rem;">
                       <div style="width:12px;height:12px;background:#00c853;border-radius:3px;"></div>
                       <span style="font-size:0.85rem;color:#e8eaf0;"><strong>≥ 0.80</strong> — Excellent</span>
                   </div>
                   <div style="display:flex;align-items:center;gap:0.5rem;">
                       <div style="width:12px;height:12px;background:#ffc107;border-radius:3px;"></div>
                       <span style="font-size:0.85rem;color:#e8eaf0;"><strong>0.50 – 0.79</strong> — Moderate</span>
                   </div>
                   <div style="display:flex;align-items:center;gap:0.5rem;">
                       <div style="width:12px;height:12px;background:#ff5252;border-radius:3px;"></div>
                       <span style="font-size:0.85rem;color:#e8eaf0;"><strong>&lt; 0.50</strong> — Needs attention</span>
                   </div>
               </div>
               <div style="margin-top:0.9rem;font-size:0.78rem;color:#8892a4;line-height:1.6;">
                   All RAGAS metrics are in the range <code>[0.0, 1.0]</code>.
                   Higher is always better. Aim for green across all metrics before moving to production.
                   If any metric is red, consult the "How to improve" column in the table above.
               </div>
           </div>""",
        unsafe_allow_html=True,
    )
