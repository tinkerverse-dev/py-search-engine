"""
Storage and Persistence Module for Search Engine.
Saves and loads the inverted index and document metadata to/from JSON files.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict
from .index import DocumentMeta, InvertedIndex, Posting


def save_index(index: InvertedIndex, filepath: str) -> None:
    """
    Atomically serializes an InvertedIndex instance to disk as JSON.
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

    target = Path(filepath)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".idx_", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_index(filepath: str) -> InvertedIndex:
    """
    Loads and validates an InvertedIndex instance from a JSON file.
    Preserves both integer and string document IDs.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Index snapshot root must be a JSON object")

    docs_raw = data.get("documents")
    postings_raw = data.get("index")
    if not isinstance(docs_raw, dict) or not isinstance(postings_raw, dict):
        raise ValueError("Index snapshot must contain 'documents' and 'index' objects")

    index = InvertedIndex()
    total_tokens = data.get("total_tokens", 0)
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int) or total_tokens < 0:
        raise ValueError("total_tokens must be a non-negative integer")
    index.total_tokens = total_tokens

    for doc_id_str, d in docs_raw.items():
        if not isinstance(d, dict):
            raise ValueError(f"Invalid document record for {doc_id_str!r}")
        if "doc_id" in d:
            doc_id = d["doc_id"]
            if isinstance(doc_id, bool) or not isinstance(doc_id, (int, str)):
                raise ValueError(f"Invalid doc_id type for {doc_id_str!r}: {type(doc_id).__name__}")
        else:
            try:
                doc_id = int(doc_id_str)
            except ValueError:
                doc_id = doc_id_str
        for req_key in ("title", "text", "length"):
            if req_key not in d:
                raise ValueError(f"Document record {doc_id_str!r} missing required field {req_key!r}")
        meta_raw = d.get("metadata", {})
        if not isinstance(meta_raw, dict):
            raise ValueError(f"Document metadata for {doc_id_str!r} must be a JSON object")
        index.documents[doc_id] = DocumentMeta(
            doc_id=doc_id,
            title=str(d["title"]),
            text=str(d["text"]),
            length=int(d["length"]),
            metadata=dict(meta_raw),
        )

    for term, postings_list in postings_raw.items():
        if not isinstance(postings_list, list):
            raise ValueError(f"Postings for term {term!r} must be a list")
        parsed_postings = []
        for p in postings_list:
            if not isinstance(p, dict):
                raise ValueError(f"Invalid posting entry for term {term!r}")
            for req_key in ("doc_id", "term_frequency", "positions"):
                if req_key not in p:
                    raise ValueError(f"Posting for term {term!r} missing required field {req_key!r}")
            p_doc_id = p["doc_id"]
            if isinstance(p_doc_id, bool) or not isinstance(p_doc_id, (int, str)):
                raise ValueError(f"Invalid posting doc_id for term {term!r}")
            if not isinstance(p["positions"], list):
                raise ValueError(f"Posting positions for term {term!r} must be a list")
            parsed_postings.append(
                Posting(
                    doc_id=p_doc_id,
                    term_frequency=int(p["term_frequency"]),
                    positions=[int(pos) for pos in p["positions"]],
                    title_frequency=int(p.get("title_frequency", 0)),
                    text_frequency=int(p.get("text_frequency", p["term_frequency"])),
                )
            )
        index.index[term] = parsed_postings

    return index
