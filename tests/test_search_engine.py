"""
Comprehensive Automated Unit Tests for Full-Text Search Engine.
Tests tokenization, stemming, inverted index operations, BM25/TF-IDF rankings,
boolean queries, phrase queries, snippet generation, and persistence.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from search_engine.index import InvertedIndex
from search_engine.query import SearchEngine
from search_engine.ranking import score_bm25, score_tfidf
from search_engine.storage import load_index, save_index
from search_engine.tokenizer import stem_word, tokenize, tokenize_with_positions


class TestSearchEngine(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine()
        self.docs = [
            (1, "The quick brown fox jumps over the lazy dog", "Fox & Dog"),
            (2, "Python is a dynamic programming language for machine learning", "Python ML"),
            (3, "Deep learning and neural networks are subfields of machine learning", "Deep Learning"),
            (4, "Building your own search engine from scratch using python algorithms", "Search Engine"),
            (5, "A compiler transforms source code into executable binary instructions", "Compilers"),
        ]
        for doc_id, text, title in self.docs:
            self.engine.add_document(doc_id, text, title=title)

    # 1. Tokenizer & Stemming Tests
    def test_stemming_rules(self):
        self.assertEqual(stem_word("running"), "run")
        self.assertEqual(stem_word("jumped"), "jump")
        self.assertEqual(stem_word("compilers"), "compiler")
        self.assertEqual(stem_word("networks"), "network")
        self.assertEqual(stem_word("quickly"), "quick")
        self.assertEqual(stem_word("optimization"), "optimizat")

    def test_tokenization_stopword_filtering(self):
        text = "This is a simple test of the tokenization system"
        tokens = tokenize(text, remove_stopwords=True, stem=True)
        self.assertNotIn("this", tokens)
        self.assertNotIn("is", tokens)
        self.assertNotIn("the", tokens)
        self.assertIn("simple", tokens)
        self.assertIn("test", tokens)
        self.assertIn("system", tokens)

    def test_tokenization_with_positions(self):
        text = "apple banana cherry"
        tokens_pos = tokenize_with_positions(text, remove_stopwords=False, stem=False)
        self.assertEqual(tokens_pos, [("apple", 0), ("banana", 1), ("cherry", 2)])

    # 2. Inverted Index Operations
    def test_inverted_index_structure(self):
        postings = self.engine.index.get_postings("learn")
        # 'learning' appears in doc 2 and doc 3
        matching_doc_ids = {p.doc_id for p in postings}
        self.assertEqual(matching_doc_ids, {2, 3})

        # Check total documents and average length
        self.assertEqual(self.engine.index.doc_count, 5)
        self.assertGreater(self.engine.index.avg_doc_length, 0.0)

    def test_inverted_index_update_document(self):
        self.engine.add_document(1, "Completely new replaced text", "New Title")
        doc = self.engine.index.get_document(1)
        self.assertEqual(doc.title, "New Title")
        # Old term 'fox' should no longer match doc 1
        fox_postings = [p for p in self.engine.index.get_postings("fox") if p.doc_id == 1]
        self.assertEqual(len(fox_postings), 0)

    def test_inverted_index_remove_document(self):
        removed = self.engine.remove_document(5)
        self.assertTrue(removed)
        self.assertIsNone(self.engine.index.get_document(5))
        self.assertEqual(self.engine.index.doc_count, 4)
        # Term unique to doc 5 should be removed from index
        self.assertEqual(len(self.engine.index.get_postings("binari")), 0)

    # 3. Relevance Ranking (BM25 & TF-IDF)
    def test_bm25_relevance_ranking(self):
        results = self.engine.search("machine learning", model="bm25")
        self.assertTrue(len(results) >= 2)
        top_doc_ids = [r.doc_id for r in results[:2]]
        # Docs 2 and 3 both contain 'machine' and 'learning'
        self.assertIn(2, top_doc_ids)
        self.assertIn(3, top_doc_ids)
        self.assertGreater(results[0].score, 0.0)

    def test_tfidf_relevance_ranking(self):
        results = self.engine.search("python programming", model="tfidf")
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].doc_id, 2)

    def test_frequency_ranking_preference(self):
        # Add doc with higher term density
        self.engine.add_document(6, "python python python code", "Heavy Python")
        results = self.engine.search("python", model="bm25")
        # Doc 6 should rank top because it mentions python 3 times
        self.assertEqual(results[0].doc_id, 6)

    # 4. Boolean Search
    def test_search_boolean_and(self):
        # 'python' is in doc 2 and doc 4. 'compiler' is in doc 5.
        matched = self.engine.search_boolean("python AND learning")
        self.assertEqual(matched, {2})

    def test_search_boolean_or(self):
        matched = self.engine.search_boolean("compiler OR dog")
        self.assertEqual(matched, {1, 5})

    def test_search_boolean_not(self):
        matched = self.engine.search_boolean("python NOT learning")
        # doc 2 has python & learning; doc 4 has python without learning
        self.assertEqual(matched, {4})

    def test_search_boolean_complex(self):
        matched = self.engine.search_boolean("machine AND learning NOT deep")
        # doc 2 has machine learning; doc 3 has deep learning
        self.assertEqual(matched, {2})

    # 5. Exact Phrase Search
    def test_search_phrase_exact_match(self):
        matched = self.engine.search_phrase("quick brown fox")
        self.assertEqual(matched, [1])

        matched_ml = self.engine.search_phrase("machine learning")
        self.assertEqual(sorted(matched_ml), [2, 3])

    def test_search_phrase_non_consecutive_does_not_match(self):
        # 'brown' and 'dog' are in doc 1, but not consecutively
        matched = self.engine.search_phrase("brown dog")
        self.assertEqual(matched, [])

    # 6. Edge Cases & Robustness
    def test_search_empty_query(self):
        results = self.engine.search("")
        self.assertEqual(results, [])

    def test_search_unknown_words(self):
        results = self.engine.search("xylophone quantum zephyr")
        self.assertEqual(results, [])

    def test_empty_index_metrics(self):
        empty_index = InvertedIndex()
        self.assertEqual(empty_index.doc_count, 0)
        self.assertEqual(empty_index.avg_doc_length, 0.0)
        bm25_scores = score_bm25(empty_index, ["test"])
        self.assertEqual(bm25_scores, {})
        tfidf_scores = score_tfidf(empty_index, ["test"])
        self.assertEqual(tfidf_scores, {})

    def test_snippet_generation(self):
        results = self.engine.search("compiler", model="bm25")
        self.assertEqual(len(results), 1)
        self.assertIn("compiler", results[0].snippet.lower())

    # 7. Persistence Save & Load
    def test_storage_save_and_load(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            temp_path = tf.name

        try:
            save_index(self.engine.index, temp_path)
            loaded_index = load_index(temp_path)
            loaded_engine = SearchEngine(loaded_index)

            self.assertEqual(loaded_engine.index.doc_count, self.engine.index.doc_count)
            orig_results = self.engine.search("machine learning")
            loaded_results = loaded_engine.search("machine learning")

            self.assertEqual(len(orig_results), len(loaded_results))
            self.assertEqual(orig_results[0].doc_id, loaded_results[0].doc_id)
            self.assertEqual(orig_results[0].score, loaded_results[0].score)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # 8. Hardened Features (Field Boosting, Fuzzy Search, Faceted Filtering, Highlighting)
    def test_field_boosting_ranking(self):
        engine = SearchEngine()
        # Doc 1 has 'rust' in title, short text
        engine.add_document(1, "A modern language for systems", title="Rust Programming")
        # Doc 2 has 'rust' only in body text, repeated twice
        engine.add_document(2, "Learning rust with rust tools", title="Systems Guide")

        # With default unboosted weights, Doc 2 with 2 occurrences might compete closely
        # With high title boost (title=3.0, text=1.0), Doc 1 must rank highest
        results = engine.search("rust", field_weights={"title": 3.0, "text": 1.0})
        self.assertEqual(results[0].doc_id, 1)

    def test_fuzzy_search_edit_distance(self):
        # Searching typo 'machne' should match 'machine' in doc 2 and 3
        fuzzy_results = self.engine.search("machne", fuzzy=True, max_edits=1)
        self.assertTrue(len(fuzzy_results) >= 2)
        matched_ids = {r.doc_id for r in fuzzy_results}
        self.assertIn(2, matched_ids)

    def test_faceted_metadata_filter(self):
        engine = SearchEngine()
        engine.add_document(1, "Fast neural network code", title="PyTorch", metadata={"category": "ai", "lang": "python"})
        engine.add_document(2, "Fast computer vision code", title="OpenCV", metadata={"category": "vision", "lang": "c++"})
        engine.add_document(3, "Fast AI models", title="TensorFlow", metadata={"category": "ai", "lang": "python"})

        # Search 'fast' with category='ai' filter
        results = engine.search("fast", filter_metadata={"category": "ai"})
        self.assertEqual(len(results), 2)
        doc_ids = {r.doc_id for r in results}
        self.assertEqual(doc_ids, {1, 3})

    def test_snippet_highlight_tags(self):
        results = self.engine.search(
            "learning",
            highlight=True,
            highlight_tags=("<mark>", "</mark>"),
        )
        self.assertTrue(len(results) > 0)
        self.assertIn("<mark>", results[0].snippet)
        self.assertIn("</mark>", results[0].snippet)

    def test_levenshtein_distance_helper(self):
        from search_engine.query import levenshtein_distance
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("python", "python"), 0)
        self.assertEqual(levenshtein_distance("pythn", "python"), 1)
        self.assertEqual(levenshtein_distance("", "test"), 4)

    def test_fuzzy_search_distance_penalty(self):
        engine = SearchEngine()
        engine.add_document(1, "Exact target word python", title="Doc Exact")
        engine.add_document(2, "Slightly different word pythons", title="Doc Plural")

        exact_res = engine.search("python", fuzzy=True, max_edits=1)
        self.assertEqual(exact_res[0].doc_id, 1)



if __name__ == "__main__":
    unittest.main()
