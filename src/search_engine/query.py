"""
Query Processor and Search Engine Orchestrator.
Supports ranked free-text search (BM25/TF-IDF), field boosting,
fuzzy search (Levenshtein distance), metadata filtering, exact phrase search,
and contextual snippet highlighting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Hashable, List, Optional, Set, Tuple
from .index import InvertedIndex
from .ranking import score_bm25, score_tfidf
from .tokenizer import tokenize, tokenize_with_positions


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Computes Levenshtein edit distance (insertions, deletions, substitutions).
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (0 if c1 == c2 else 1)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


@dataclass
class SearchResult:
    doc_id: Hashable
    score: float
    title: str
    snippet: str
    metadata: Dict[str, Any]


class SearchEngine:
    def __init__(self, index: Optional[InvertedIndex] = None):
        self.index = index if index is not None else InvertedIndex()

    def add_document(
        self,
        doc_id: Hashable,
        text: str,
        title: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.index.add_document(doc_id, text, title=title, metadata=metadata)

    def remove_document(self, doc_id: Hashable) -> bool:
        return self.index.remove_document(doc_id)

    def search(
        self,
        query: str,
        top_k: int = 10,
        model: str = "bm25",
        fuzzy: bool = False,
        max_edits: int = 1,
        filter_metadata: Optional[Dict[str, Any]] = None,
        field_weights: Optional[Dict[str, float]] = None,
        highlight: bool = False,
        highlight_tags: Tuple[str, str] = ("<mark>", "</mark>"),
    ) -> List[SearchResult]:
        """
        Ranked free-text search using BM25 or TF-IDF,
        with optional fuzzy matching, metadata filtering, and field boosting.
        """
        if top_k <= 0:
            return []
        if max_edits < 0:
            raise ValueError("max_edits must be non-negative")

        model_key = model.lower()
        if model_key not in ("bm25", "tfidf"):
            raise ValueError(f"Unsupported ranking model: {model!r}")

        raw_terms = tokenize(query, remove_stopwords=True, stem=True)
        if not raw_terms:
            return []

        weighted_terms: List[Tuple[str, float]] = []
        if fuzzy:
            vocab = sorted(self.index.vocabulary())
            vocab_set = set(vocab)
            for term in raw_terms:
                if term in vocab_set:
                    weighted_terms.append((term, 1.0))
                else:
                    best_match: Optional[str] = None
                    best_dist = max_edits + 1
                    for candidate in vocab:
                        if abs(len(candidate) - len(term)) > max_edits:
                            continue
                        dist = levenshtein_distance(term, candidate)
                        if dist <= max_edits and dist < best_dist:
                            best_dist = dist
                            best_match = candidate

                    if best_match is not None:
                        weighted_terms.append((best_match, 1.0 / (1.0 + best_dist)))
                    else:
                        weighted_terms.append((term, 1.0))
        else:
            weighted_terms = [(t, 1.0) for t in raw_terms]

        scorer = score_tfidf if model_key == "tfidf" else score_bm25
        raw_scores: Dict[Hashable, float] = {}
        for term, penalty in weighted_terms:
            term_scores = scorer(self.index, [term], field_weights=field_weights)
            for doc_id, term_score in term_scores.items():
                raw_scores[doc_id] = raw_scores.get(doc_id, 0.0) + (term_score * penalty)

        if not raw_scores:
            return []

        expanded_terms = [t for t, _ in weighted_terms]

        # Filter by metadata if specified
        filtered_scores: Dict[Hashable, float] = {}
        for doc_id, score in raw_scores.items():
            doc_meta = self.index.get_document(doc_id)
            if not doc_meta:
                continue

            if filter_metadata:
                match = True
                for k, v in filter_metadata.items():
                    if k not in doc_meta.metadata or doc_meta.metadata[k] != v:
                        match = False
                        break
                if not match:
                    continue

            filtered_scores[doc_id] = score

        if not filtered_scores:
            return []

        sorted_docs = sorted(
            filtered_scores.items(),
            key=lambda item: (-item[1], str(item[0])),
        )[:top_k]

        results = []
        for doc_id, score in sorted_docs:
            doc_meta = self.index.get_document(doc_id)
            if not doc_meta:
                continue

            snippet = self._generate_snippet(
                doc_meta.text,
                expanded_terms,
                highlight=highlight,
                highlight_tags=highlight_tags,
            )
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=round(score, 4),
                    title=doc_meta.title,
                    snippet=snippet,
                    metadata=doc_meta.metadata,
                )
            )

        return results

    def search_boolean(self, boolean_query: str) -> Set[Hashable]:
        """
        Evaluates boolean expressions with AND, OR, and NOT keywords.
        """
        tokens = boolean_query.strip().split()
        if not tokens:
            return set()

        all_doc_ids = set(self.index.documents.keys())
        current_set: Optional[Set[Hashable]] = None
        current_op = "OR"

        i = 0
        while i < len(tokens):
            token = tokens[i]
            upper_token = token.upper()

            if upper_token in ("AND", "OR", "NOT"):
                current_op = upper_token
                i += 1
                continue

            stemmed = tokenize(token, remove_stopwords=False, stem=True)
            if not stemmed:
                i += 1
                continue
            term = stemmed[0]
            term_docs = {p.doc_id for p in self.index.get_postings(term)}

            if current_set is None:
                if current_op == "NOT":
                    current_set = all_doc_ids - term_docs
                else:
                    current_set = term_docs
            else:
                if current_op == "AND":
                    current_set = current_set & term_docs
                elif current_op == "OR":
                    current_set = current_set | term_docs
                elif current_op == "NOT":
                    current_set = current_set - term_docs

            i += 1

        return current_set if current_set is not None else set()

    def search_phrase(self, phrase: str) -> List[Hashable]:
        """
        Exact phrase search: words must occur adjacently in sequence.
        """
        tokens_with_pos = tokenize_with_positions(phrase, remove_stopwords=False, stem=True)
        if not tokens_with_pos:
            return []

        phrase_terms = [t[0] for t in tokens_with_pos]
        if len(phrase_terms) == 1:
            return [p.doc_id for p in self.index.get_postings(phrase_terms[0])]

        first_term = phrase_terms[0]
        first_postings = self.index.get_postings(first_term)
        if not first_postings:
            return []

        matching_docs: List[Hashable] = []

        for p1 in first_postings:
            doc_id = p1.doc_id
            start_positions = p1.positions

            for start_pos in start_positions:
                found_full_sequence = True
                for offset, next_term in enumerate(phrase_terms[1:], start=1):
                    next_postings = [
                        p for p in self.index.get_postings(next_term) if p.doc_id == doc_id
                    ]
                    if not next_postings or (start_pos + offset) not in next_postings[0].positions:
                        found_full_sequence = False
                        break

                if found_full_sequence:
                    if doc_id not in matching_docs:
                        matching_docs.append(doc_id)
                    break

        return matching_docs

    def _generate_snippet(
        self,
        text: str,
        query_terms: List[str],
        max_chars: int = 120,
        highlight: bool = False,
        highlight_tags: Tuple[str, str] = ("<mark>", "</mark>"),
    ) -> str:
        """
        Extracts a relevant text snippet surrounding query terms, with optional highlight tags.
        """
        lower_text = text.lower()
        first_index = -1
        for term in query_terms:
            idx = lower_text.find(term)
            if idx != -1:
                if first_index == -1 or idx < first_index:
                    first_index = idx

        if first_index == -1:
            snippet = text[:max_chars] + ("..." if len(text) > max_chars else "")
            return snippet

        start = max(0, first_index - 30)
        end = min(len(text), first_index + max_chars)
        snippet = text[start:end].strip()

        if highlight and query_terms:
            open_tag, close_tag = highlight_tags
            unique_terms = sorted(set(query_terms), key=len, reverse=True)
            pattern = re.compile(
                r"\b(" + "|".join(re.escape(t) for t in unique_terms) + r"\w*)\b",
                re.IGNORECASE,
            )
            snippet = pattern.sub(lambda m: f"{open_tag}{m.group(0)}{close_tag}", snippet)

        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
        return f"{prefix}{snippet}{suffix}"
