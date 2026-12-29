"""String similarity and edit-distance metrics for fuzzy matching."""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str, case_sensitive: bool = False) -> str:
    """Normalize Unicode, collapse whitespace, and optionally lowercase."""
    normalized = unicodedata.normalize("NFKC", text).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized if case_sensitive else normalized.casefold()


def tokenize(text: str, case_sensitive: bool = False) -> list[str]:
    """Split text into word tokens after normalization."""
    return _TOKEN_RE.findall(normalize_text(text, case_sensitive=case_sensitive))


def levenshtein_distance(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # Ensure b is the shorter string for O(min(m, n)) memory usage.
    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        current = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            current.append(
                min(
                    previous[j] + 1,      # deletion
                    current[j - 1] + 1,   # insertion
                    previous[j - 1] + cost,  # substitution
                )
            )
        previous = current
    return previous[-1]


def levenshtein_ratio(a: str, b: str, case_sensitive: bool = False) -> float:
    """Return normalized Levenshtein similarity in [0.0, 1.0]."""
    sa = normalize_text(a, case_sensitive=case_sensitive)
    sb = normalize_text(b, case_sensitive=case_sensitive)
    if sa == sb:
        return 1.0
    max_len = max(len(sa), len(sb))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(sa, sb) / max_len)


def damerau_levenshtein_distance(a: str, b: str) -> int:
    """Compute Optimal String Alignment (restricted Damerau-Levenshtein) distance."""
    if a == b:
        return 0
    len_a, len_b = len(a), len(b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    dp = [[0] * (len_b + 1) for _ in range(len_a + 1)]
    for i in range(len_a + 1):
        dp[i][0] = i
    for j in range(len_b + 1):
        dp[0][j] = j

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[len_a][len_b]


def damerau_levenshtein_ratio(a: str, b: str, case_sensitive: bool = False) -> float:
    """Return normalized Damerau-Levenshtein similarity in [0.0, 1.0]."""
    sa = normalize_text(a, case_sensitive=case_sensitive)
    sb = normalize_text(b, case_sensitive=case_sensitive)
    if sa == sb:
        return 1.0
    max_len = max(len(sa), len(sb))
    if max_len == 0:
        return 1.0
    return 1.0 - (damerau_levenshtein_distance(sa, sb) / max_len)


def jaro_winkler_similarity(
    a: str,
    b: str,
    prefix_weight: float = 0.1,
    case_sensitive: bool = False,
) -> float:
    """Compute Jaro-Winkler similarity in [0.0, 1.0]."""
    sa = normalize_text(a, case_sensitive=case_sensitive)
    sb = normalize_text(b, case_sensitive=case_sensitive)
    if sa == sb:
        return 1.0
    len_a, len_b = len(sa), len(sb)
    if len_a == 0 or len_b == 0:
        return 0.0

    match_distance = max(max(len_a, len_b) // 2 - 1, 0)
    a_matches = [False] * len_a
    b_matches = [False] * len_b
    matches = 0

    for i in range(len_a):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len_b)
        for j in range(start, end):
            if not b_matches[j] and sa[i] == sb[j]:
                a_matches[i] = True
                b_matches[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len_a):
        if a_matches[i]:
            while not b_matches[k]:
                k += 1
            if sa[i] != sb[k]:
                transpositions += 1
            k += 1

    jaro = (
        (matches / len_a)
        + (matches / len_b)
        + ((matches - transpositions / 2) / matches)
    ) / 3.0

    prefix_len = 0
    for ch_a, ch_b in zip(sa[:4], sb[:4]):
        if ch_a == ch_b:
            prefix_len += 1
        else:
            break

    return min(1.0, jaro + prefix_len * prefix_weight * (1.0 - jaro))


def token_sort_ratio(a: str, b: str, case_sensitive: bool = False) -> float:
    """Compare strings by sorting their word tokens before scoring."""
    tokens_a = " ".join(sorted(tokenize(a, case_sensitive=case_sensitive)))
    tokens_b = " ".join(sorted(tokenize(b, case_sensitive=case_sensitive)))
    return damerau_levenshtein_ratio(tokens_a, tokens_b, case_sensitive=True)


def token_set_ratio(a: str, b: str, case_sensitive: bool = False) -> float:
    """Compare strings by shared and remaining unique token sets."""
    set_a = set(tokenize(a, case_sensitive=case_sensitive))
    set_b = set(tokenize(b, case_sensitive=case_sensitive))
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    intersection = sorted(set_a & set_b)
    diff_a = sorted(set_a - set_b)
    diff_b = sorted(set_b - set_a)

    t0 = " ".join(intersection)
    t1 = " ".join(intersection + diff_a)
    t2 = " ".join(intersection + diff_b)

    return max(
        damerau_levenshtein_ratio(t0, t1, case_sensitive=True),
        damerau_levenshtein_ratio(t0, t2, case_sensitive=True),
        damerau_levenshtein_ratio(t1, t2, case_sensitive=True),
    )


def _fuzzy_token_overlap(a: str, b: str, case_sensitive: bool = False) -> float:
    """Average best Damerau-Levenshtein similarity for each query token in target."""
    q_tokens = tokenize(a, case_sensitive=case_sensitive)
    t_tokens = tokenize(b, case_sensitive=case_sensitive)
    if not q_tokens or not t_tokens:
        return 0.0
    total = 0.0
    for q_tok in q_tokens:
        best = max(
            damerau_levenshtein_ratio(q_tok, t_tok, case_sensitive=True)
            for t_tok in t_tokens
        )
        total += best
    return total / len(q_tokens)


def hybrid_ratio(a: str, b: str, case_sensitive: bool = False) -> float:
    """Balanced composite score combining edit, prefix, and token similarity."""
    dl = damerau_levenshtein_ratio(a, b, case_sensitive=case_sensitive)
    jw = jaro_winkler_similarity(a, b, case_sensitive=case_sensitive)
    ts = token_sort_ratio(a, b, case_sensitive=case_sensitive)
    tset = token_set_ratio(a, b, case_sensitive=case_sensitive)
    base = max(0.55 * dl + 0.45 * jw, 0.95 * ts, 0.90 * tset)
    # Handle partial multi-word queries containing typos (e.g. "indoor localzation").
    q_len = len(tokenize(a, case_sensitive=case_sensitive))
    t_len = len(tokenize(b, case_sensitive=case_sensitive))
    if q_len >= 1 and t_len > q_len:
        fto = _fuzzy_token_overlap(a, b, case_sensitive=case_sensitive)
        return max(base, 0.92 * fto)
    return base


ScorerFunc = Callable[[str, str, bool], float]

SCORERS: dict[str, ScorerFunc] = {
    "hybrid": hybrid_ratio,
    "levenshtein": levenshtein_ratio,
    "damerau": damerau_levenshtein_ratio,
    "jaro_winkler": jaro_winkler_similarity,
    "token_sort": token_sort_ratio,
    "token_set": token_set_ratio,
}
