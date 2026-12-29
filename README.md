<p align="center">
  <img src="assets/banner.jpg" alt="WaddleSearch Banner" width="100%">
</p>

<h1 align="center">WaddleSearch</h1>

<p align="center">
  <strong>Zero-dependency Python fuzzy search &amp; string matching engine with trigram indexing.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Dependencies-Zero-0EA5E9" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/Tests-12%2F12%20passing-10B981" alt="Tests Passing">
  <img src="https://img.shields.io/badge/License-MIT-F59E0B" alt="MIT License">
</p>

---

## Overview

**WaddleSearch** provides fast, accurate typo-tolerant search using only the Python standard library. It combines edit-distance, prefix, and token-based similarity metrics with an automatic trigram inverted index for larger corpora — making it easy to drop into CLI tools, RAG pre-filters, autocomplete widgets, and developer utilities.

## Architecture

```mermaid
flowchart LR
    Q["Query String"] --> N["normalize_text()"]
    N --> T{"Corpus &gt; 200?"}
    T -- "Yes" --> IDX["TrigramIndex\ncandidate retrieval"]
    T -- "No" --> ALL["Scan all documents"]
    IDX --> S["Similarity Scorer\n(hybrid / edit / token)"]
    ALL --> S
    S --> R["Ranked SearchResult[]"]
```

## Features

- **Multiple Similarity Metrics**:
  - `levenshtein_distance` / `levenshtein_ratio` — memory-efficient $O(\min(m, n))$ edit distance.
  - `damerau_levenshtein_distance` / `damerau_levenshtein_ratio` — treats adjacent swaps (`teh` ↔ `the`) as 1 edit.
  - `jaro_winkler_similarity` — favors matching prefixes for names and short identifiers.
  - `token_sort_ratio` — word-order insensitive matching.
  - `token_set_ratio` — handles duplicate tokens and subsets gracefully.
  - `hybrid_ratio` — default balanced scorer with multi-word partial typo matching.
- **Trigram Inverted Index** (`TrigramIndex`): automatically activates when indexing > 200 items to keep queries fast.
- **Rich Document API** (`FuzzySearcher`): attach metadata, configure thresholds/scorers, and add/remove documents dynamically.
- **Built-in CLI** (`waddle-search`): fuzzy filter lines from any file or `stdin`.
- **Zero External Dependencies**: pure Python 3.9+ stdlib.

## Project Structure

```text
waddle-search/
├── assets/
│   └── banner.jpg              # Hero banner
├── src/
│   └── waddle_search/
│       ├── __init__.py         # Public API exports
│       ├── metrics.py          # Edit-distance, Jaro-Winkler, token & hybrid scorers
│       ├── index.py            # Trigram inverted index
│       ├── engine.py           # FuzzySearcher, SearchConfig, SearchResult
│       └── cli.py              # Command-line search tool
├── tests/
│   └── test_waddle_search.py   # 12 unit tests (metrics, index, engine, CLI)
├── pyproject.toml
└── README.md
```

## Installation

```bash
git clone https://github.com/rakibdipu/waddle-search.git
cd waddle-search
pip install -e .
```

## Quick Start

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

### Command Line

```bash
printf "WiFi CSI Indoor Localization\nBridge SHM Digital Twin\nAgroBot Robotics\n" \
  | waddle-search "localizaton" -n 2 -s hybrid
```

*(Without installing, run with `PYTHONPATH=src python3 -m waddle_search.cli ...`)*

## API Reference

| Symbol | Purpose |
|---|---|
| `FuzzySearcher(items, config)` | Main search engine supporting `add`, `add_many`, `remove`, `search`, `match_one`. |
| `SearchConfig` | Configure `scorer`, `threshold`, `case_sensitive`, `use_trigram_index`, `max_candidates`. |
| `SearchResult` | Frozen result dataclass with `text`, `score`, `doc_id`, and `metadata`. |
| `TrigramIndex` | Standalone inverted index mapping padded 3-grams to document IDs. |
| `SCORERS` | Dictionary mapping scorer names (`hybrid`, `levenshtein`, `damerau`, `jaro_winkler`, `token_sort`, `token_set`) to callables. |

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

MIT License
