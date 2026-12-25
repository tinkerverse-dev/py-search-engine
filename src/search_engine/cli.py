"""Interactive/one-shot CLI demo for the BM25/TF-IDF full-text search engine."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .query import SearchEngine

SAMPLE_CORPUS = [
    ("doc-1", "Building an inverted index with positional postings in Python", {"topic": "ir"}),
    ("doc-2", "Okapi BM25 ranking balances term frequency saturation and document length", {"topic": "ranking"}),
    ("doc-3", "Levenshtein edit distance enables tolerant fuzzy query matching", {"topic": "fuzzy"}),
    ("doc-4", "Exact phrase queries inspect adjacent token offsets in postings", {"topic": "ir"}),
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Full-text search engine demo CLI")
    parser.add_argument("query", nargs="?", default="BM25 ranking")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", choices=["bm25", "tfidf"], default="bm25")
    parser.add_argument("--fuzzy", action="store_true")
    args = parser.parse_args(argv)

    if args.top_k <= 0:
        print("Error: --top-k must be positive", file=sys.stderr)
        return 1

    engine = SearchEngine()
    for doc_id, body, meta in SAMPLE_CORPUS:
        engine.add_document(doc_id, body, title=doc_id, metadata=meta)

    results = engine.search(args.query, top_k=args.top_k, model=args.model, fuzzy=args.fuzzy)
    print(f"Query: {args.query!r} | Model: {args.model} | Hits: {len(results)}")
    for hit in results:
        print(f"  [{hit.score:.4f}] {hit.doc_id}: {hit.snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
