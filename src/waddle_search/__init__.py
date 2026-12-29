"""WaddleSearch: Zero-dependency fuzzy search and string matching engine."""

from .engine import FuzzySearcher, SearchConfig, SearchDocument, SearchResult
from .index import TrigramIndex, extract_trigrams
from .metrics import (
    SCORERS,
    damerau_levenshtein_distance,
    damerau_levenshtein_ratio,
    hybrid_ratio,
    jaro_winkler_similarity,
    levenshtein_distance,
    levenshtein_ratio,
    normalize_text,
    token_set_ratio,
    token_sort_ratio,
    tokenize,
)

__all__ = [
    "FuzzySearcher",
    "SCORERS",
    "SearchConfig",
    "SearchDocument",
    "SearchResult",
    "TrigramIndex",
    "damerau_levenshtein_distance",
    "damerau_levenshtein_ratio",
    "extract_trigrams",
    "hybrid_ratio",
    "jaro_winkler_similarity",
    "levenshtein_distance",
    "levenshtein_ratio",
    "normalize_text",
    "token_set_ratio",
    "token_sort_ratio",
    "tokenize",
]
__version__ = "0.1.0"
