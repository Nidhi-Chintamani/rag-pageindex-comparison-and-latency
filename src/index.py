import os
import json
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import joblib
import numpy as np

from .utils import ensure_dir


def build_index(
    pages: List[Dict],
    output_dir: str,
    index_name: str,
    embed: bool = False,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> str:
    ensure_dir(output_dir)
    texts = [p["text"] for p in pages]
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)

    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts)
    tfidf = normalize(tfidf)

    embeddings = None
    if embed:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is required for embeddings. "
                "Install it from requirements.txt"
            ) from exc
        model = SentenceTransformer(embed_model)
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

    index_path = os.path.join(output_dir, f"{index_name}.pkl")
    joblib.dump(
        {
            "pages": pages,
            "bm25": bm25,
            "vectorizer": vectorizer,
            "tfidf": tfidf,
            "embeddings": embeddings,
            "embed_model": embed_model if embed else None,
        },
        index_path,
    )

    pages_path = os.path.join(output_dir, f"{index_name}_pages.jsonl")
    with open(pages_path, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=True) + "\n")

    return index_path
