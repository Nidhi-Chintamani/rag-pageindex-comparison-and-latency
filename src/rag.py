import os
import time
import re
from typing import List, Dict
import requests


def generate_rag_answer(query: str, pages: List[Dict], model: str = "gpt-4o-mini") -> Dict:
    window = int(os.getenv("RAG_CONTEXT_WINDOW", "1800"))
    context = "\n\n".join(
        f"[Page {p['page_number']}]\n{_focus_context(p.get('text', p.get('snippet', '')), query, window)}"
        for p in pages
    )
    system_prompt = (
        "Answer the user question using ONLY the provided context. "
        "If the answer is not in the context, say 'Not found in provided pages.'"
    )

    # Prefer OpenAI if key exists, otherwise fall back to Ollama local model.
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if api_key:
        try:
            from openai import OpenAI
        except Exception:
            return {
                "answer": "RAG disabled: openai package not installed.",
                "model": None,
                "latency_ms": None,
            }
        client = OpenAI(api_key=api_key)
        start = time.perf_counter()
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"},
            ],
            temperature=0,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        return {
            "answer": resp.output_text,
            "model": model,
            "latency_ms": latency_ms,
        }

    ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    start = time.perf_counter()
    try:
        resp = requests.post(
            ollama_url,
            json={
                "model": ollama_model,
                "prompt": (
                    f"{system_prompt}\n\nQuestion: {query}\n\nContext:\n{context}\n\nAnswer:"
                ),
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        latency_ms = int((time.perf_counter() - start) * 1000)
        return {
            "answer": data.get("response", "").strip(),
            "model": ollama_model,
            "latency_ms": latency_ms,
        }
    except Exception:
        return {
            "answer": "RAG disabled: no OPENAI_API_KEY and Ollama is not available.",
            "model": None,
            "latency_ms": None,
        }


def _focus_context(text: str, query: str, window: int) -> str:
    if not text:
        return ""
    terms = _query_terms(query)
    if not terms:
        return text[:window]
    lower = text.lower()
    for term in terms:
        idx = lower.find(term)
        if idx != -1:
            start = max(0, idx - window // 2)
            end = min(len(text), start + window)
            return text[start:end]
    return text[:window]


def _query_terms(query: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    return [w for w in words if len(w) >= 4]
