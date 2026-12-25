"""CLI smoke and adversarial regression tests for search_engine."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.query import SearchEngine
from search_engine.ranking import score_bm25
from search_engine.storage import load_index, save_index


class TestSearchCliAndHardening(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "src")
        return subprocess.run(
            [sys.executable, "-m", "search_engine.cli", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_cli_returns_bm25_hit(self) -> None:
        proc = self._run_cli("BM25 ranking")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("doc-2", proc.stdout)

    def test_cli_rejects_non_positive_top_k(self) -> None:
        proc = self._run_cli("BM25", "--top-k", "0")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("--top-k", proc.stderr)

    def test_negative_top_k_returns_empty(self) -> None:
        engine = SearchEngine()
        engine.add_document(1, "python search engine", title="Doc 1")
        self.assertEqual(engine.search("python", top_k=0), [])
        self.assertEqual(engine.search("python", top_k=-2), [])

    def test_invalid_model_and_params_rejected(self) -> None:
        engine = SearchEngine()
        engine.add_document(1, "python search", title="Doc 1")
        with self.assertRaises(ValueError):
            engine.search("python", model="unknown-model")
        with self.assertRaises(ValueError):
            engine.search("python", fuzzy=True, max_edits=-1)
        with self.assertRaises(ValueError):
            score_bm25(engine.index, ["python"], k1=-0.5)
        with self.assertRaises(ValueError):
            score_bm25(engine.index, ["python"], b=1.5)
        with self.assertRaises(ValueError):
            engine.search("python", field_weights={"title": -1.0, "text": 1.0})

    def test_storage_roundtrip_string_doc_ids_and_validation(self) -> None:
        engine = SearchEngine()
        engine.add_document("doc-alpha", "Okapi BM25 ranking", title="Alpha", metadata={"tag": "ir"})
        engine.add_document("doc-beta", "Exact phrase postings", title="Beta", metadata={"tag": "pos"})
        with tempfile.TemporaryDirectory() as tmpdir:
            snap = Path(tmpdir) / "index.json"
            save_index(engine.index, str(snap))
            reloaded = load_index(str(snap))
            self.assertEqual(set(reloaded.documents.keys()), {"doc-alpha", "doc-beta"})
            reloaded_engine = SearchEngine(reloaded)
            hits = reloaded_engine.search("BM25")
            self.assertEqual([h.doc_id for h in hits], ["doc-alpha"])

            bad = Path(tmpdir) / "bad.json"
            bad.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_index(str(bad))

    def test_highlight_tags_with_backslashes_safe(self) -> None:
        engine = SearchEngine()
        engine.add_document(1, "Learning search algorithms", title="Doc")
        hits = engine.search("learning", highlight=True, highlight_tags=(r"\1<", r">\g<0>"))
        self.assertEqual(len(hits), 1)
        self.assertIn(r"\1<Learning>\g<0>", hits[0].snippet)

    def test_metadata_filter_distinguishes_missing_key_from_none(self) -> None:
        engine = SearchEngine()
        engine.add_document(1, "python engine", metadata={"owner": None})
        engine.add_document(2, "python engine", metadata={})
        hits = engine.search("python", filter_metadata={"owner": None})
        self.assertEqual([h.doc_id for h in hits], [1])

    def test_load_index_rejects_malformed_document_records_with_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, payload in (
                ("unhashable.json", '{"total_tokens": 1, "documents": {"1": {"doc_id": [1], "title": "a", "text": "b", "length": 1}}, "index": {}}'),
                ("missing_text.json", '{"total_tokens": 1, "documents": {"1": {"doc_id": 1, "title": "a", "length": 1}}, "index": {}}'),
                ("bad_meta.json", '{"total_tokens": 1, "documents": {"1": {"doc_id": 1, "title": "a", "text": "b", "length": 1, "metadata": []}}, "index": {}}'),
            ):
                bad = Path(tmpdir) / name
                bad.write_text(payload, encoding="utf-8")
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        load_index(str(bad))
            legacy = Path(tmpdir) / "legacy_dashes.json"
            legacy.write_text('{"total_tokens": 1, "documents": {"--5": {"title": "a", "text": "b", "length": 1}}, "index": {}}', encoding="utf-8")
            loaded = load_index(str(legacy))
            self.assertIn("--5", loaded.documents)
