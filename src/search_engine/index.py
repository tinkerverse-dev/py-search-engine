"""
Inverted Index Implementation for Full-Text Search.
Stores term postings lists with positional metadata, field breakdown, and document metrics.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from .tokenizer import tokenize_with_positions


@dataclass
class Posting:
    doc_id: int
    term_frequency: int
    positions: List[int] = field(default_factory=list)
    title_frequency: int = 0
    text_frequency: int = 0


@dataclass
class DocumentMeta:
    doc_id: int
    title: str
    text: str
    length: int
    metadata: Dict = field(default_factory=dict)


class InvertedIndex:
    def __init__(self):
        # term -> List[Posting]
        self.index: Dict[str, List[Posting]] = defaultdict(list)
        # doc_id -> DocumentMeta
        self.documents: Dict[int, DocumentMeta] = {}
        # cached total tokens across all documents
        self.total_tokens: int = 0

    def add_document(
        self,
        doc_id: int,
        text: str,
        title: str = "",
        metadata: Optional[Dict] = None,
    ) -> None:
        """
        Indexes a document into the inverted index with title and body field differentiation.
        """
        if doc_id in self.documents:
            self.remove_document(doc_id)

        title_tokens = tokenize_with_positions(title, remove_stopwords=False, stem=True) if title else []
        text_tokens = tokenize_with_positions(text, remove_stopwords=False, stem=True)
        doc_length = len(title_tokens) + len(text_tokens)

        # Count frequencies per field
        title_term_counts: Dict[str, int] = defaultdict(int)
        for term, _ in title_tokens:
            title_term_counts[term] += 1

        text_term_positions: Dict[str, List[int]] = defaultdict(list)
        for term, pos in text_tokens:
            text_term_positions[term].append(pos)

        all_terms = set(title_term_counts.keys()) | set(text_term_positions.keys())
        for term in all_terms:
            t_freq = title_term_counts[term]
            txt_positions = text_term_positions[term]
            txt_freq = len(txt_positions)
            total_freq = t_freq + txt_freq

            posting = Posting(
                doc_id=doc_id,
                term_frequency=total_freq,
                positions=txt_positions,
                title_frequency=t_freq,
                text_frequency=txt_freq,
            )
            self.index[term].append(posting)

        self.documents[doc_id] = DocumentMeta(
            doc_id=doc_id,
            title=title or f"Document {doc_id}",
            text=text,
            length=doc_length,
            metadata=metadata or {},
        )
        self.total_tokens += doc_length

    def remove_document(self, doc_id: int) -> bool:
        """
        Removes a document and all its postings from the index.
        """
        if doc_id not in self.documents:
            return False

        doc_meta = self.documents.pop(doc_id)
        self.total_tokens -= doc_meta.length

        # Clean up postings
        empty_terms = []
        for term, postings in self.index.items():
            self.index[term] = [p for p in postings if p.doc_id != doc_id]
            if not self.index[term]:
                empty_terms.append(term)

        for term in empty_terms:
            del self.index[term]

        return True

    def get_postings(self, term: str) -> List[Posting]:
        """
        Returns the postings list for a given term.
        """
        return self.index.get(term, [])

    def get_document(self, doc_id: int) -> Optional[DocumentMeta]:
        """
        Retrieves metadata for a document ID.
        """
        return self.documents.get(doc_id)

    @property
    def doc_count(self) -> int:
        return len(self.documents)

    @property
    def avg_doc_length(self) -> float:
        if not self.documents:
            return 0.0
        return self.total_tokens / len(self.documents)

    def vocabulary(self) -> Set[str]:
        return set(self.index.keys())
