from typing import List, Dict
import joblib
import numpy as np
import time


def load_index(index_path: str) -> Dict:
    return joblib.load(index_path)


def search(index: Dict, query: str, top_k: int = 5) -> Dict[str, List[Dict]]:
    pages = index["pages"]
    bm25 = index["bm25"]
    vectorizer = index["vectorizer"]
    tfidf = index["tfidf"]
    embeddings = index.get("embeddings")
    embed_model = index.get("embed_model")

    timings = {}

    t0 = time.perf_counter()
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_norm = _minmax_norm(bm25_scores)
    bm25_top = np.argsort(bm25_scores)[::-1][:top_k]
    timings["bm25"] = int((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    q_vec = vectorizer.transform([query])
    tfidf_scores = (tfidf @ q_vec.T).toarray().ravel()
    tfidf_norm = _minmax_norm(tfidf_scores)
    tfidf_top = np.argsort(tfidf_scores)[::-1][:top_k]
    timings["tfidf"] = int((time.perf_counter() - t0) * 1000)

    results = {
        "bm25": _format_hits(pages, bm25_scores, bm25_norm, bm25_top),
        "tfidf": _format_hits(pages, tfidf_scores, tfidf_norm, tfidf_top),
    }

    if embeddings is not None:
        t0 = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is required for embeddings search. "
                "Install it from requirements.txt"
            ) from exc
        model = SentenceTransformer(embed_model)
        q_emb = model.encode([query], convert_to_numpy=True)
        q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q_emb = q_emb / q_norm
        emb_scores = (embeddings @ q_emb.T).ravel()
        emb_norm = _minmax_norm(emb_scores)
        emb_top = np.argsort(emb_scores)[::-1][:top_k]
        results["embeddings"] = _format_hits(pages, emb_scores, emb_norm, emb_top)
        timings["embeddings"] = int((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        results["hybrid"] = _hybrid_hits(pages, bm25_scores, emb_scores, top_k)
        timings["hybrid"] = int((time.perf_counter() - t0) * 1000)

    results["timings_ms"] = timings
    return results


def _hybrid_hits(pages: List[Dict], bm25_scores, emb_scores, top_k: int) -> List[Dict]:
    bm25_norm = _minmax_norm(bm25_scores)
    emb_norm = _minmax_norm(emb_scores)
    hybrid_scores = 0.5 * bm25_norm + 0.5 * emb_norm
    top = np.argsort(hybrid_scores)[::-1][:top_k]
    return _format_hits(pages, hybrid_scores, hybrid_scores, top)


def _minmax_norm(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    mn = scores.min()
    mx = scores.max()
    if mx - mn == 0:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


def _format_hits(pages: List[Dict], scores, norm_scores, indices) -> List[Dict]:
    hits = []
    for idx in indices:
        page = pages[idx]
        snippet = page["text"]
        hits.append({
            "page_number": page["page_number"],
            "score": float(scores[idx]),
            "score_normalized": float(norm_scores[idx]),
            "snippet": snippet,
            "source_url": page.get("source_url"),
        })
    return hits
