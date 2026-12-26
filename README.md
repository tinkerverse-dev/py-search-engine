# py-search-engine

[![CI](https://github.com/tinkerverse-dev/py-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-search-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A full-text search engine implemented in pure Python using only the standard library.

Documents pass through normalization, optional stopword removal, suffix stemming, and positional indexing into an in-memory inverted index. Queries support Okapi BM25 and vector-space TF-IDF scoring, title/body field boosting, boolean expressions (`AND`, `OR`, `NOT`), exact positional phrase matching, Levenshtein fuzzy expansion, metadata filtering, snippet highlighting, and atomic JSON snapshots.

## Architecture

```text
Document (title, body, metadata)
   |
   v
tokenizer.py  --> lowercase, stopword filter, rule-based stemmer, word offsets
   |
   v
index.py      --> InvertedIndex: term -> [Posting(doc_id, tf, positions, title/text)]
   |
   +--> ranking.py  (Okapi BM25 / TF-IDF with field weights)
   +--> query.py    (boolean ops, adjacent phrase scan, fuzzy edits, snippet highlight)
   `--> storage.py  (atomic JSON save/load preserving int and string doc IDs)
```

```text
src/search_engine/
|-- tokenizer.py   # Case-folding, stopword filtering, suffix stemming, token offsets
|-- index.py       # Inverted postings lists with per-field frequencies and positions
|-- ranking.py     # Okapi BM25 and TF-IDF scorers with parameter and weight guards
|-- query.py       # Free-text, boolean, exact phrase, fuzzy search, and safe snippets
|-- storage.py     # Atomic JSON snapshot writer and schema-validated loader
`-- cli.py         # Demo CLI querying an embedded technical corpus
```

## Quick Start

Run the full unit, persistence, and CLI test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the CLI against the embedded sample corpus:

```bash
PYTHONPATH=src python -m search_engine.cli "BM25 ranking" --top-k 2
```

Sample output:

```text
Query: 'BM25 ranking' | Model: bm25 | Hits: 1
  [2.3133] doc-2: Okapi BM25 ranking balances term frequency saturation and document length
```

## Programmatic Usage

```python
from search_engine import SearchEngine

engine = SearchEngine()
engine.add_document("doc-1", "Okapi BM25 balances term saturation", title="BM25", metadata={"topic": "ir"})
hits = engine.search("bm25", model="bm25", field_weights={"title": 2.0, "text": 1.0}, highlight=True)
```

## Design Trade-Offs and Scope

- **In-memory postings with JSON snapshots**: Postings lists stay in memory and persist atomically to JSON rather than using disk-backed LSM segments or variable-byte gap encoding, keeping scoring math and phrase traversal readable.
- **Deterministic fuzzy expansion**: When `fuzzy=True`, candidate vocabulary terms are scanned in sorted order with length-difference pruning and per-term `1 / (1 + edit_distance)` score attenuation rather than a BK-tree or Levenshtein automaton.
- **Left-to-right boolean parser**: `search_boolean()` evaluates `AND`, `OR`, and `NOT` left-to-right on whitespace-delimited clauses; parenthesized precedence trees are out of scope.
- **Rule-based English stemmer**: `stem_word()` handles common English plural, participle, and derivational suffixes instead of a full Snowball/Porter2 state machine.

## License

MIT License. See [LICENSE](LICENSE).
