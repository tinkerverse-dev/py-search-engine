"""
Relevance Scoring Models: TF-IDF and Okapi BM25 with Field Weighting.
Calculates statistical match scores between query terms and indexed documents.
"""

from __future__ import annotations

import math
from typing import Dict, Hashable, List, Optional
from .index import InvertedIndex


def _validate_field_weights(field_weights: Optional[Dict[str, float]]) -> tuple[float, float]:
    if not field_weights:
        return 1.0, 1.0
    w_title = float(field_weights.get("title", 1.0))
    w_text = float(field_weights.get("text", 1.0))
    if not (math.isfinite(w_title) and math.isfinite(w_text)) or w_title < 0.0 or w_text < 0.0:
        raise ValueError("field_weights values must be finite and non-negative")
    return w_title, w_text


def score_bm25(
    index: InvertedIndex,
    query_terms: List[str],
    k1: float = 1.5,
    b: float = 0.75,
    field_weights: Optional[Dict[str, float]] = None,
) -> Dict[Hashable, float]:
    """
    Computes Okapi BM25 relevance scores for all matching documents,
    with optional field boosting (e.g. title vs text).
    """
    if not math.isfinite(k1) or k1 < 0.0:
        raise ValueError("k1 must be finite and non-negative")
    if not math.isfinite(b) or not (0.0 <= b <= 1.0):
        raise ValueError("b must be finite and within [0.0, 1.0]")

    scores: Dict[Hashable, float] = {}
    total_docs = index.doc_count
    avg_len = index.avg_doc_length

    if total_docs == 0 or avg_len == 0.0:
        return scores

    w_title, w_text = _validate_field_weights(field_weights)

    for term in query_terms:
        postings = index.get_postings(term)
        df = len(postings)
        if df == 0:
            continue

        # Standard Robertson-Sparck Jones IDF with smoothing
        idf = math.log(((total_docs - df + 0.5) / (df + 0.5)) + 1.0)

        for p in postings:
            doc = index.get_document(p.doc_id)
            if not doc:
                continue

            doc_len = doc.length
            if field_weights:
                tf = (p.title_frequency * w_title) + (p.text_frequency * w_text)
            else:
                tf = float(p.term_frequency)

            if tf <= 0.0:
                continue

            denominator = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
            if denominator == 0.0:
                continue

            term_score = idf * ((tf * (k1 + 1.0)) / denominator)
            scores[p.doc_id] = scores.get(p.doc_id, 0.0) + term_score

    return scores


def score_tfidf(
    index: InvertedIndex,
    query_terms: List[str],
    field_weights: Optional[Dict[str, float]] = None,
) -> Dict[Hashable, float]:
    """
    Computes standard Vector Space TF-IDF scores for matching documents,
    with optional field boosting.
    """
    scores: Dict[Hashable, float] = {}
    total_docs = index.doc_count

    if total_docs == 0:
        return scores

    w_title, w_text = _validate_field_weights(field_weights)

    for term in query_terms:
        postings = index.get_postings(term)
        df = len(postings)
        if df == 0:
            continue

        idf = math.log((total_docs / (df + 1.0))) + 1.0

        for p in postings:
            doc = index.get_document(p.doc_id)
            if not doc or doc.length == 0:
                continue

            if field_weights:
                tf_val = ((p.title_frequency * w_title) + (p.text_frequency * w_text)) / doc.length
            else:
                tf_val = p.term_frequency / doc.length

            if tf_val <= 0.0:
                continue

            scores[p.doc_id] = scores.get(p.doc_id, 0.0) + (tf_val * idf)

    return scores
