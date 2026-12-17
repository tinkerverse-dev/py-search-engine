"""CLI smoke test for search_engine.cli."""

import subprocess
import sys
import unittest
from pathlib import Path


class TestSearchCli(unittest.TestCase):
    def test_cli_returns_bm25_hit(self) -> None:
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "search_engine.cli", "BM25 ranking"],
            cwd=root,
            env={"PYTHONPATH": str(root / "src")},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("doc-2", proc.stdout)
