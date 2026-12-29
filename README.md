<p align="center">
  <img src="assets/banner.jpg" alt="WaddleSearch Banner" width="100%">
</p>

# WaddleSearch

A clean, zero-dependency Python fuzzy search and string matching engine with trigram indexing.

> Upgraded from the original `raisavar/fuzzy-waddle` scaffold into a real, tested Python package.

## Features

- **Multiple similarity metrics** (`waddle_search.metrics`):
  - `levenshtein_distance` / `levenshtein_ratio`
  - `damerau_levenshtein_distance` / `damerau_levenshtein_ratio` (handles adjacent transpositions)
  - `jaro_winkler_similarity` (strong for short names and prefixes)
  - `token_sort_ratio` (word-order insensitive)
  - `token_set_ratio` (subset / duplicate-token friendly)
  - `hybrid_ratio` (balanced default composite score)
- **Fast trigram inverted index** (`TrigramIndex`) automatically used for larger corpora (> 200 items).
- **Rich `FuzzySearcher` API** with metadata, configurable thresholds, case-sensitivity, and top-k ranking.
- **Built-in CLI** (`waddle-search`) for searching text files or `stdin`.
- **Zero external dependencies** (Python 3.9+ standard library only).

## Installation

```bash
pip install -e .
```

## Quick Usage

### Python API

```python
from waddle_search import FuzzySearcher, SearchConfig

items = [
    "WiFi CSI Indoor Localization",
    "Bridge Structural Health Monitoring",
    "Autonomous Agricultural Robotics",
    "Railway Level Crossing Safety",
]

searcher = FuzzySearcher(items, config=SearchConfig(scorer="hybrid", threshold=0.5))
for hit in searcher.search("indoor localzation", limit=3):
    print(f"{hit.score:.3f}  {hit.text}")
```

### CLI

```bash
printf "alpha\nbeta\nalphabet\ngamma\n" | PYTHONPATH=src python3 -m waddle_search.cli "alphab" -n 2
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
