# py-search-engine

A full-text search engine written in pure Python 3.11 with no external packages.

It builds an in-memory inverted index storing positional term occurrences, then evaluates queries with Okapi BM25 or TF-IDF scoring, multi-field title boosting, boolean `AND`/`OR`/`NOT` operators, exact phrase matching, Levenshtein fuzzy tolerance, metadata filtering, snippet highlighting, and JSON index serialization.

## Architecture

```text
src/search_engine/
|-- tokenizer.py   # Normalization, stopword handling, lightweight stemming, and token offsets
|-- index.py       # Inverted postings lists with per-field positional records
|-- ranking.py     # Okapi BM25 and TF-IDF scoring functions
|-- query.py       # Query parser for phrases, boolean clauses, fuzzy matching, and snippets
|-- storage.py     # Save/load index snapshots to JSON on disk
`-- cli.py         # Demo CLI querying an embedded technical corpus
```

## Quick Start

```bash
python -m unittest discover -s tests -v
PYTHONPATH=src python -m search_engine.cli "BM25 ranking"
```

## Scope Boundaries

The index stores postings cleanly in memory with JSON persistence rather than disk-backed compressed skip-lists, keeping scoring formulas and boolean tree evaluation transparent.

## License

MIT License. See [LICENSE](LICENSE).
