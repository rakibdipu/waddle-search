"""High-level fuzzy search engine built on metrics and trigram indexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .index import TrigramIndex
from .metrics import SCORERS, normalize_text


@dataclass(frozen=True)
class SearchDocument:
    """Indexed document record."""

    doc_id: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """Single ranked fuzzy search hit."""

    text: str
    score: float
    doc_id: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchConfig:
    """Configuration options for `FuzzySearcher`."""

    scorer: str = "hybrid"
    threshold: float = 0.5
    case_sensitive: bool = False
    use_trigram_index: bool = True
    max_candidates: int = 250


class FuzzySearcher:
    """Fuzzy search and matching engine with optional trigram pre-filtering."""

    def __init__(
        self,
        items: Optional[Iterable[str]] = None,
        config: Optional[SearchConfig] = None,
    ) -> None:
        self.config = config or SearchConfig()
        if self.config.scorer not in SCORERS:
            valid = ", ".join(sorted(SCORERS))
            raise ValueError(
                f"Unknown scorer {self.config.scorer!r}. Choose one of: {valid}"
            )
        self._scorer = SCORERS[self.config.scorer]
        self._docs: dict[int, SearchDocument] = {}
        self._index = TrigramIndex(case_sensitive=self.config.case_sensitive)
        self._next_id = 0

        if items:
            self.add_many(items)

    def add(self, text: str, metadata: Optional[dict[str, Any]] = None) -> int:
        """Add a single text entry and return its assigned document ID."""
        doc_id = self._next_id
        self._next_id += 1
        doc = SearchDocument(doc_id=doc_id, text=text, metadata=metadata or {})
        self._docs[doc_id] = doc
        if self.config.use_trigram_index:
            self._index.add(doc_id, text)
        return doc_id

    def add_many(self, items: Iterable[str]) -> list[int]:
        """Add multiple text entries and return their assigned document IDs."""
        return [self.add(item) for item in items]

    def remove(self, doc_id: int) -> bool:
        """Remove a document by ID. Returns True if it existed."""
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        if self.config.use_trigram_index:
            self._index.remove(doc_id)
        return True

    def search(
        self,
        query: str,
        limit: int = 10,
        threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search indexed documents and return top matches sorted by score."""
        if not self._docs or limit <= 0:
            return []

        norm_query = normalize_text(query, case_sensitive=self.config.case_sensitive)
        if not norm_query:
            return []

        min_score = self.config.threshold if threshold is None else threshold

        # For small corpora, scan all docs directly so very short queries never miss.
        if self.config.use_trigram_index and len(self._docs) > 200:
            candidate_ids = self._index.candidates(
                query,
                max_candidates=self.config.max_candidates,
                min_shared=1,
            )
            if not candidate_ids:
                candidate_ids = list(self._docs.keys())
        else:
            candidate_ids = list(self._docs.keys())

        results: list[SearchResult] = []
        for doc_id in candidate_ids:
            doc = self._docs[doc_id]
            score = self._scorer(query, doc.text, self.config.case_sensitive)
            if score >= min_score:
                results.append(
                    SearchResult(
                        text=doc.text,
                        score=round(score, 4),
                        doc_id=doc.doc_id,
                        metadata=doc.metadata,
                    )
                )

        results.sort(key=lambda item: (-item.score, len(item.text), item.text))
        return results[:limit]

    def match_one(
        self,
        query: str,
        threshold: Optional[float] = None,
    ) -> Optional[SearchResult]:
        """Return the single best match above threshold, or None."""
        hits = self.search(query, limit=1, threshold=threshold)
        return hits[0] if hits else None

    def __len__(self) -> int:
        return len(self._docs)
