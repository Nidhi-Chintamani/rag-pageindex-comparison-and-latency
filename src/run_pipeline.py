import argparse
import os
import time

from .config import get_settings
from .sec_client import SecClient
from .extract import extract_pages
from .index import build_index
from .query import load_index, search
from .rag import generate_rag_answer
from .utils import ensure_dir


def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    ensure_dir(settings.data_dir)
    ensure_dir(settings.output_dir)

    client = SecClient(settings.sec_user_agent, settings.sec_rate_limit_per_sec)

    cik = args.cik
    if not cik:
        cik = client.lookup_cik_by_ticker(args.ticker)
        if not cik:
            raise RuntimeError(f"Ticker not found: {args.ticker}")

    filing = client.get_latest_filing(cik, args.form)
    out_dir = os.path.join(settings.data_dir, f"{cik}_{args.form}_{filing['filing_date']}")
    ensure_dir(out_dir)

    file_path, source_url = client.download_filing(
        filing["cik"], filing["accession_no"], filing["primary_doc"], out_dir
    )

    pages = extract_pages(file_path, source_url, chars_per_page=args.chars_per_page)
    if not pages:
        raise RuntimeError("No pages extracted. The document may be scanned or empty.")

    index_name = f"{cik}_{args.form}_{filing['filing_date']}"
    index_path = build_index(
        pages,
        settings.output_dir,
        index_name,
        embed=args.embed,
        embed_model=args.embed_model,
    )
    print(f"Index built: {index_path} (pages={len(pages)})")

    if args.query:
        idx = load_index(index_path)
        t0 = time.perf_counter()
        results = search(idx, args.query, top_k=args.top_k)
        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        print("\nBM25 Top Results:")
        for hit in results["bm25"]:
            print(
                f"- p{hit['page_number']} score={hit['score']:.3f} "
                f"({hit['score_normalized'] * 100:.1f}%) {hit['snippet']}"
            )
        print("\nTF-IDF Top Results:")
        for hit in results["tfidf"]:
            print(
                f"- p{hit['page_number']} score={hit['score']:.3f} "
                f"({hit['score_normalized'] * 100:.1f}%) {hit['snippet']}"
            )
        if "embeddings" in results:
            print("\nEmbeddings Top Results:")
            for hit in results["embeddings"]:
                print(
                    f"- p{hit['page_number']} score={hit['score']:.3f} "
                    f"({hit['score_normalized'] * 100:.1f}%) {hit['snippet']}"
                )
        if "hybrid" in results:
            print("\nHybrid Top Results:")
            for hit in results["hybrid"]:
                print(
                    f"- p{hit['page_number']} score={hit['score']:.3f} "
                    f"({hit['score_normalized'] * 100:.1f}%) {hit['snippet']}"
                )
        print(f"\nRetrieval latency: {retrieval_ms} ms")

        if args.rag:
            basis = results.get("hybrid") or results.get("embeddings") or results.get("bm25", [])
            top_pages = basis[: args.rag_top_k]
            rag = generate_rag_answer(args.query, top_pages, model=args.rag_model)
            print("\nRAG Answer:")
            print(rag["answer"])
            if rag["latency_ms"] is not None:
                print(f"RAG latency: {rag['latency_ms']} ms (model={rag['model']})")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SEC Page Index Pipeline")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ticker", help="Company ticker, e.g., AAPL")
    group.add_argument("--cik", help="Company CIK, e.g., 0000320193")
    p.add_argument("--form", default="10-K", help="SEC form type (default: 10-K)")
    p.add_argument("--chars-per-page", type=int, default=4000)
    p.add_argument("--query", help="Optional query to test retrieval")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--embed", action="store_true", help="Enable embeddings index")
    p.add_argument(
        "--embed-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformers model name",
    )
    p.add_argument("--rag", action="store_true", help="Generate a RAG answer from top pages")
    p.add_argument("--rag-top-k", type=int, default=3)
    p.add_argument("--rag-model", default="gpt-4o-mini")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run(args)
