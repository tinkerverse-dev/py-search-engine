"""
Storage and Persistence Module for Search Engine.
Saves and loads the inverted index and document metadata to/from JSON files.
"""

import json
from typing import Any, Dict
from .index import DocumentMeta, InvertedIndex, Posting


def save_index(index: InvertedIndex, filepath: str) -> None:
    """
    Serializes an InvertedIndex instance to disk as JSON.
    """
    data: Dict[str, Any] = {
        "total_tokens": index.total_tokens,
        "documents": {
            str(doc_id): {
                "doc_id": meta.doc_id,
                "title": meta.title,
                "text": meta.text,
                "length": meta.length,
                "metadata": meta.metadata,
            }
            for doc_id, meta in index.documents.items()
        },
        "index": {
            term: [
                {
                    "doc_id": p.doc_id,
                    "term_frequency": p.term_frequency,
                    "positions": p.positions,
                    "title_frequency": p.title_frequency,
                    "text_frequency": p.text_frequency,
                }
                for p in postings
            ]
            for term, postings in index.index.items()
        },
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_index(filepath: str) -> InvertedIndex:
    """
    Loads an InvertedIndex instance from a JSON file.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    index = InvertedIndex()
    index.total_tokens = data.get("total_tokens", 0)

    for doc_id_str, d in data.get("documents", {}).items():
        doc_id = int(doc_id_str)
        index.documents[doc_id] = DocumentMeta(
            doc_id=doc_id,
            title=d["title"],
            text=d["text"],
            length=d["length"],
            metadata=d.get("metadata", {}),
        )

    for term, postings_list in data.get("index", {}).items():
        index.index[term] = [
            Posting(
                doc_id=p["doc_id"],
                term_frequency=p["term_frequency"],
                positions=p["positions"],
                title_frequency=p.get("title_frequency", 0),
                text_frequency=p.get("text_frequency", p["term_frequency"]),
            )
            for p in postings_list
        ]

    return index
