import os
import glob
import sys
import time
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from .query import load_index, search
except ImportError:
    from src.query import load_index, search
from src.rag import generate_rag_answer


st.set_page_config(page_title="SEC Page Index", layout="wide")

st.markdown(
    """
    <style>
      .result-card {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        background: #ffffff;
      }
      .result-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-weight: 600;
        margin-bottom: 6px;
      }
      .score-pill {
        background: #0f172a;
        color: #ffffff;
        padding: 3px 8px;
        border-radius: 999px;
        font-size: 12px;
      }
      .meta {
        color: #6b7280;
        font-size: 12px;
        margin-top: 6px;
      }
      .perf-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(140px, 1fr));
        gap: 8px;
        margin-top: 6px;
        margin-bottom: 6px;
      }
      .perf-card {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 8px 10px;
        background: #ffffff;
      }
      .perf-label {
        font-size: 11px;
        color: #6b7280;
        margin-bottom: 4px;
      }
      .perf-value {
        font-size: 12px;
        font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SEC Page Index")
st.caption("Search real SEC filings with BM25, TF‑IDF, embeddings, and hybrid ranking.")

index_dir = os.path.join(PROJECT_ROOT, "output")
index_files = sorted(glob.glob(os.path.join(index_dir, "*.pkl")))

if not index_files:
    st.warning("No index files found. Run the pipeline first to build an index.")
    st.stop()

index_path = st.selectbox("Select index", index_files)
query = st.text_input("Search query", "climate risk")
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    top_k = st.slider("Top K", min_value=3, max_value=15, value=5, step=1)
with col2:
    show_full = st.toggle("Show full text", value=False)
with col3:
    run_btn = st.button("Search", use_container_width=True)

if run_btn and query:
    idx = load_index(index_path)
    t0 = time.perf_counter()
    results = search(idx, query, top_k=top_k)
    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    st.caption(f"Retrieval latency: {retrieval_ms} ms")

    basis = results.get("hybrid") or results.get("embeddings") or results.get("bm25", [])
    top_pages = basis[:3]
    rag = generate_rag_answer(query, top_pages)

    st.subheader("Performance Comparison")
    timings = results.get("timings_ms", {})
    rag_ms = rag["latency_ms"]
    end_to_end = retrieval_ms + rag_ms if rag_ms is not None else None

    def to_sec(ms_val):
        if ms_val is None:
            return "N/A"
        return f"{ms_val / 1000:.2f} s"

    perf_items = [
        ("Hybrid", to_sec(timings.get("hybrid", 0))),
        ("BM25", to_sec(timings.get("bm25", 0))),
        ("TF‑IDF", to_sec(timings.get("tfidf", 0))),
        ("Embeddings", to_sec(timings.get("embeddings", 0))),
        ("RAG", to_sec(rag_ms)),
        ("Retrieval (total)", to_sec(retrieval_ms)),
        ("End‑to‑End", to_sec(end_to_end)),
    ]

    perf_html = "".join(
        f"""
        <div class="perf-card">
          <div class="perf-label">{label}</div>
          <div class="perf-value">{value}</div>
        </div>
        """
        for label, value in perf_items
    )

    st.markdown(
        f"""
        <div class="perf-grid">
          {perf_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = ["Hybrid", "BM25", "TF‑IDF", "Embeddings", "RAG"]
    t_hybrid, t_bm25, t_tfidf, t_embed, t_rag = st.tabs(tabs)

    def render_hits(target, hits):
        if not hits:
            target.info("No results.")
            return
        for hit in hits:
            score_pct = hit["score_normalized"] * 100
            text = hit["snippet"] if show_full else hit["snippet"][:1200]
            target.markdown(
                f"""
<div class="result-card">
  <div class="result-header">
    <div>Page {hit['page_number']}</div>
    <div class="score-pill">{score_pct:.1f}%</div>
  </div>
  <div>{text}</div>
  <div class="meta">{hit.get('source_url','')}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    with t_hybrid:
        render_hits(t_hybrid, results.get("hybrid", []))
    with t_bm25:
        render_hits(t_bm25, results.get("bm25", []))
    with t_tfidf:
        render_hits(t_tfidf, results.get("tfidf", []))
    with t_embed:
        render_hits(t_embed, results.get("embeddings", []))

    with t_rag:
        st.subheader("RAG Answer")
        st.write(rag["answer"])
        if rag["latency_ms"] is not None:
            st.caption(f"RAG latency: {rag['latency_ms']} ms (model={rag['model']})")
            st.caption(
                f"End-to-end (retrieval + RAG): {retrieval_ms + rag['latency_ms']} ms"
            )
        else:
            st.caption("RAG disabled (no API key or Ollama not available).")
