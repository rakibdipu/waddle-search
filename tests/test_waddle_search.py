import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from waddle_search import (
    FuzzySearcher,
    SearchConfig,
    TrigramIndex,
    damerau_levenshtein_distance,
    damerau_levenshtein_ratio,
    jaro_winkler_similarity,
    levenshtein_distance,
    levenshtein_ratio,
    token_set_ratio,
    token_sort_ratio,
)
from waddle_search.cli import main as cli_main


class TestMetrics(unittest.TestCase):
    def test_levenshtein_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("same", "same"), 0)

    def test_levenshtein_ratio(self) -> None:
        self.assertEqual(levenshtein_ratio("Python", "python"), 1.0)
        self.assertLess(levenshtein_ratio("Python", "python", case_sensitive=True), 1.0)
        self.assertAlmostEqual(levenshtein_ratio("kitten", "sitting"), 4 / 7, places=4)

    def test_damerau_levenshtein_transposition(self) -> None:
        # Adjacent swap costs 1 under Damerau-Levenshtein vs 2 under Levenshtein.
        self.assertEqual(damerau_levenshtein_distance("ca", "ac"), 1)
        self.assertEqual(levenshtein_distance("ca", "ac"), 2)
        self.assertGreater(
            damerau_levenshtein_ratio("teh", "the"),
            levenshtein_ratio("teh", "the"),
        )

    def test_jaro_winkler(self) -> None:
        self.assertEqual(jaro_winkler_similarity("hello", "hello"), 1.0)
        self.assertEqual(jaro_winkler_similarity("", "hello"), 0.0)
        self.assertGreater(
            jaro_winkler_similarity("martha", "marhta"),
            0.9,
        )

    def test_token_ratios(self) -> None:
        self.assertEqual(token_sort_ratio("deep learning ai", "ai deep learning"), 1.0)
        self.assertEqual(
            token_set_ratio("python fuzzy search engine", "fuzzy search"),
            1.0,
        )


class TestTrigramIndex(unittest.TestCase):
    def test_add_query_remove(self) -> None:
        idx = TrigramIndex()
        idx.add(1, "indoor localization")
        idx.add(2, "structural health monitoring")
        idx.add(3, "agricultural robotics")

        self.assertEqual(len(idx), 3)
        cands = idx.candidates("localisation")
        self.assertIn(1, cands)

        idx.remove(1)
        self.assertEqual(len(idx), 2)
        self.assertNotIn(1, idx.candidates("localization"))


class TestFuzzySearcher(unittest.TestCase):
    def test_basic_typo_search(self) -> None:
        corpus = [
            "WiFi CSI Indoor Localization",
            "Bridge Structural Health Monitoring",
            "Autonomous Agricultural Robotics",
            "Railway Level Crossing Safety",
        ]
        searcher = FuzzySearcher(corpus)
        results = searcher.search("indoor localzation")
        self.assertTrue(results)
        self.assertEqual(results[0].text, "WiFi CSI Indoor Localization")
        self.assertGreaterEqual(results[0].score, 0.8)

    def test_metadata_and_remove(self) -> None:
        searcher = FuzzySearcher()
        doc_id = searcher.add("Smart Context Manager", metadata={"lang": "python"})
        match = searcher.match_one("smart contxt")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.metadata["lang"], "python")

        self.assertTrue(searcher.remove(doc_id))
        self.assertFalse(searcher.remove(doc_id))
        self.assertIsNone(searcher.match_one("smart contxt"))

    def test_invalid_scorer_raises(self) -> None:
        with self.assertRaises(ValueError):
            FuzzySearcher(config=SearchConfig(scorer="nonexistent"))

    def test_trigram_large_corpus(self) -> None:
        items = [f"sensor_node_{i:04d}" for i in range(300)]
        items.append("spirometer_calibration_unit")
        searcher = FuzzySearcher(items)
        match = searcher.match_one("spiro calibration")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.text, "spirometer_calibration_unit")

    def test_empty_query(self) -> None:
        searcher = FuzzySearcher(["alpha", "beta"])
        self.assertEqual(searcher.search("   "), [])


class TestCLI(unittest.TestCase):
    def test_cli_stdin(self) -> None:
        fake_stdin = io.StringIO("alpha\nbeta\ngamma\nalphabet\n")
        buf = io.StringIO()
        with patch("sys.stdin", fake_stdin), redirect_stdout(buf):
            code = cli_main(["alphabe", "--limit", "2", "--threshold", "0.5"])
        self.assertEqual(code, 0)
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith("\talphabet"))


if __name__ == "__main__":
    unittest.main()
