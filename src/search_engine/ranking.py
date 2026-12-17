"""
Relevance Scoring Models: TF-IDF and Okapi BM25 with Field Weighting.
Calculates statistical match scores between query terms and indexed documents.
"""

import math
from typing import Dict, List, Optional
from .index import InvertedIndex


def score_bm25(
    index: InvertedIndex,
    query_terms: List[str],
    k1: float = 1.5,
    b: float = 0.75,
    field_weights: Optional[Dict[str, float]] = None,
) -> Dict[int, float]:
    """
    Computes Okapi BM25 relevance scores for all matching documents,
    with optional field boosting (e.g. title vs text).
    """
    scores: Dict[int, float] = {}
    total_docs = index.doc_count
    avg_len = index.avg_doc_length

    if total_docs == 0 or avg_len == 0.0:
        return scores

    w_title = field_weights.get("title", 1.0) if field_weights else 1.0
    w_text = field_weights.get("text", 1.0) if field_weights else 1.0

    for term in query_terms:
        postings = index.get_postings(term)
        df = len(postings)
        if df == 0:
            continue

        # Standard Robertson-Spärck Jones IDF with smoothing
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
) -> Dict[int, float]:
    """
    Computes standard Vector Space TF-IDF scores for matching documents,
    with optional field boosting.
    """
    scores: Dict[int, float] = {}
    total_docs = index.doc_count

    if total_docs == 0:
        return scores

    w_title = field_weights.get("title", 1.0) if field_weights else 1.0
    w_text = field_weights.get("text", 1.0) if field_weights else 1.0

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

            scores[p.doc_id] = scores.get(p.doc_id, 0.0) + (tf_val * idf)

    return scores
