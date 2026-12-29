"""Lightweight trigram inverted index for fast fuzzy candidate retrieval."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .metrics import normalize_text


def extract_trigrams(text: str, case_sensitive: bool = False) -> set[str]:
    """Extract padded character trigrams from normalized text."""
    normalized = normalize_text(text, case_sensitive=case_sensitive)
    if not normalized:
        return set()
    padded = f"  {normalized}  "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


class TrigramIndex:
    """In-memory inverted index mapping trigrams to document IDs."""

    def __init__(self, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive
        self._postings: dict[str, set[int]] = defaultdict(set)
        self._doc_trigrams: dict[int, set[str]] = {}

    def add(self, doc_id: int, text: str) -> None:
        """Insert or replace a document's trigrams in the index."""
        if doc_id in self._doc_trigrams:
            self.remove(doc_id)
        trigrams = extract_trigrams(text, case_sensitive=self.case_sensitive)
        self._doc_trigrams[doc_id] = trigrams
        for gram in trigrams:
            self._postings[gram].add(doc_id)

    def add_many(self, items: Iterable[tuple[int, str]]) -> None:
        """Bulk-insert `(doc_id, text)` pairs."""
        for doc_id, text in items:
            self.add(doc_id, text)

    def remove(self, doc_id: int) -> None:
        """Remove a document from the index if present."""
        old_trigrams = self._doc_trigrams.pop(doc_id, None)
        if not old_trigrams:
            return
        for gram in old_trigrams:
            posting = self._postings.get(gram)
            if posting is not None:
                posting.discard(doc_id)
                if not posting:
                    del self._postings[gram]

    def candidates(
        self,
        query: str,
        max_candidates: int = 200,
        min_shared: int = 1,
    ) -> list[int]:
        """Return candidate document IDs ranked by shared trigram count."""
        q_trigrams = extract_trigrams(query, case_sensitive=self.case_sensitive)
        if not q_trigrams:
            return []

        counts: dict[int, int] = defaultdict(int)
        for gram in q_trigrams:
            for doc_id in self._postings.get(gram, ()):
                counts[doc_id] += 1

        ranked = [
            (doc_id, count)
            for doc_id, count in counts.items()
            if count >= min_shared
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:max_candidates]]

    def __len__(self) -> int:
        return len(self._doc_trigrams)
