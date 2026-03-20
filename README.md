# SEC Page Index (Real 10-K PDFs/HTML)

Build a **page-level index** on real SEC filings. Downloads the latest 10-K (or 10-Q), extracts pages (PDF) or pseudo-pages (HTML), and creates a searchable index (BM25 + TF‑IDF + optional embeddings).

## Why this is real
Data comes directly from the SEC EDGAR system. You must provide a valid `SEC_USER_AGENT` per SEC guidelines.

## Setup

```bash
cd "/Users/nidhichintamani/Documents/Projects/sec-page-index"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:

```bash
cp .env.example .env
# edit SEC_USER_AGENT to include your real email
```

Example:
```
SEC_USER_AGENT=PageIndexDemo/1.0 (yourname@gmail.com)
SEC_RATE_LIMIT_PER_SEC=2
```

## Run (Ticker)

```bash
PYTHONPATH=. python3 -m src.run_pipeline --ticker AAPL --form 10-K --query "climate risk" --top-k 3
```

## Run (CIK)

```bash
PYTHONPATH=. python3 -m src.run_pipeline --cik 0000320193 --form 10-K --query "greenhouse gas" --top-k 5
```

## Run with embeddings (optional)

```bash
PYTHONPATH=. python3 -m src.run_pipeline --ticker AAPL --form 10-K --embed --query "climate risk" --top-k 5
```

## Streamlit UI

```bash
PYTHONPATH=. streamlit run src/ui.py
```

## RAG (optional)
Set `OPENAI_API_KEY` in `.env` (cloud RAG), or run a local LLM via Ollama (free), then enable **Generate RAG answer** in the UI or run:

```bash
PYTHONPATH=. python3 -m src.run_pipeline --ticker AAPL --form 10-K --embed --query "climate risk" --rag --rag-top-k 3
```

The CLI and UI display **retrieval latency** vs **RAG latency** for a direct efficiency comparison.

### Local RAG with Ollama (no API key)
1. Install Ollama and pull a model:
```
ollama pull llama3
```
2. Ensure Ollama is running (default port `11434`), then set:
```
OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=llama3
```

## Output
- `data/` downloaded filing
- `output/*.pkl` index
- `output/*_pages.jsonl` page map

## Notes
- If the SEC filing only has HTML, the pipeline uses **pseudo-pages** (fixed character windows). For true page numbers, use PDF filings.
- Some filings may be scanned or empty; if so, try a different company or form type.
