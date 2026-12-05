"""Entity-Verified Semantic Micro-Cache using FAISS + Constrained-Slot Verifier."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from pydantic import BaseModel, Field

from backend.core.embedder import EMBEDDING_DIM, SharedEmbedder

_QUARTER_RE = re.compile(r"\b(q[1-4])\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9])(\d[\d,]*(?:\.\d+)?%?)")
_NEGATION_RE = re.compile(
    r"\b(not|never|no|without|cannot|can't|couldn't|doesn't|don't|didn't|"
    r"isn't|aren't|won't|wouldn't|shouldn't|except|excluding|exclude)\b",
    re.IGNORECASE,
)
_CAP_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9\-]{1,}(?:'s|’s)?)\b")

_COMMON_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "will",
    "would", "should", "may", "might", "must", "have", "has", "had",
    "show", "tell", "give", "list", "explain", "calculate", "compute",
    "compare", "check", "find", "get", "provide", "analyze", "describe",
    "please", "the", "a", "an", "in", "on", "at", "for", "of", "to", "from",
    "with", "by", "about", "after", "before", "between", "under", "over",
    "if", "and", "or", "not", "this", "that", "these", "those", "my", "our",
    "your", "their", "its", "it", "i", "we", "you", "they", "me", "us",
}

_DOMAIN_ENTITIES = {
    "mumbai", "delhi", "bengaluru", "bangalore", "singapore", "london",
    "hyderabad", "india", "uk", "ncr",
    "standard", "enterprise", "sovereign", "starter", "growth",
    "pci", "pci-dss", "rbi", "mas", "fca", "upi", "imps", "neft", "rtgs",
    "fast", "fps", "hsm", "sla", "kyc", "kyb", "pan", "mdr", "arr",
    "inr", "sgd", "gbp", "usd", "visa", "mastercard", "annual", "monthly",
}


class ConstrainedSlots(BaseModel):
    """Deterministic slot signature extracted from a query."""

    numbers: set[str] = Field(default_factory=set)
    dates_periods: set[str] = Field(default_factory=set)
    negations: set[str] = Field(default_factory=set)
    entities: set[str] = Field(default_factory=set)


class CacheEntry(BaseModel):
    """Stored semantic cache record scoped by tenant_id."""

    entry_id: str
    tenant_id: str = "default"
    query: str
    answer: str
    slots: ConstrainedSlots


class CacheLookupResult(BaseModel):
    """Structured result of a semantic micro-cache lookup."""

    hit: bool
    answer: Optional[str] = None
    matched_query: Optional[str] = None
    similarity_score: float = 0.0
    blocked_by_slot_verifier: bool = False
    mismatch_reason: Optional[str] = None
    latency_ms: float = 0.0


def _normalize_number(token: str) -> str:
    is_pct = token.endswith("%")
    raw = token[:-1] if is_pct else token
    raw = raw.replace(",", "")
    try:
        val = float(raw)
        formatted = str(int(val)) if val.is_integer() else f"{val:g}"
    except ValueError:
        formatted = raw
    return f"{formatted}%" if is_pct else formatted


def extract_constrained_slots(query: str) -> ConstrainedSlots:
    """Extract numbers, periods/dates, negations, and entities from text."""
    quarters = {m.lower() for m in _QUARTER_RE.findall(query)}
    years = {m.lower() for m in _YEAR_RE.findall(query)}
    months = {m.lower() for m in _MONTH_RE.findall(query)}
    dates_periods = quarters | years | months

    raw_numbers = _NUMBER_RE.findall(query)
    numbers: set[str] = set()
    for tok in raw_numbers:
        norm = _normalize_number(tok)
        # Keep years in dates_periods rather than duplicating as plain numbers
        if norm in years:
            continue
        numbers.add(norm)

    negations = {m.lower() for m in _NEGATION_RE.findall(query)}

    entities: set[str] = set()
    # 1. Domain entity lexicon match (case-insensitive, possessive-safe)
    cleaned_words = re.findall(r"[a-zA-Z0-9\-]+(?:'s|’s)?", query.lower())
    for word in cleaned_words:
        base = re.sub(r"(?:'s|’s)$", "", word)
        if base in _DOMAIN_ENTITIES:
            entities.add(base)

    # 2. Proper nouns / acronyms from casing
    for match in _CAP_ENTITY_RE.findall(query):
        base = re.sub(r"(?:'s|’s)$", "", match).lower()
        if base in _COMMON_STOPWORDS or base in months or base in quarters:
            continue
        if len(base) >= 2:
            entities.add(base)

    return ConstrainedSlots(
        numbers=numbers,
        dates_periods=dates_periods,
        negations=negations,
        entities=entities,
    )


def verify_slot_compatibility(
    incoming_query: str, cached_query: str
) -> tuple[bool, Optional[str]]:
    """Reject cache reuse if constrained slots differ between incoming and cached queries."""
    inc = extract_constrained_slots(incoming_query)
    cac = extract_constrained_slots(cached_query)

    if inc.negations != cac.negations:
        return (
            False,
            f"Negation mismatch: incoming={sorted(inc.negations)} vs cached={sorted(cac.negations)}",
        )
    if inc.numbers != cac.numbers:
        return (
            False,
            f"Number mismatch: incoming={sorted(inc.numbers)} vs cached={sorted(cac.numbers)}",
        )
    if inc.dates_periods != cac.dates_periods:
        return (
            False,
            f"Period mismatch: incoming={sorted(inc.dates_periods)} vs cached={sorted(cac.dates_periods)}",
        )
    if inc.entities != cac.entities:
        return (
            False,
            f"Entity mismatch: incoming={sorted(inc.entities)} vs cached={sorted(cac.entities)}",
        )

    return True, None


class EntityVerifiedSemanticCache:
    """Tenant-isolated FAISS micro-cache guarded by deterministic slot verification."""

    def __init__(
        self,
        embedder: Optional[SharedEmbedder] = None,
        persist_path: Optional[Path | str] = None,
        similarity_threshold: float = 0.90,
    ) -> None:
        self.embedder = embedder or SharedEmbedder.get_instance()
        self.persist_path = Path(persist_path) if persist_path else None
        self.similarity_threshold = similarity_threshold
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.entries: list[CacheEntry] = []

        if self.persist_path and self.persist_path.exists():
            self.load()

    def size(self) -> int:
        return len(self.entries)

    def clear(self) -> None:
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.entries.clear()
        if self.persist_path and self.persist_path.exists():
            self.persist_path.unlink()

    def store(
        self,
        query: str,
        answer: str,
        tenant_id: str = "default",
    ) -> CacheEntry:
        """Embed and store a verified query-answer pair under tenant_id."""
        vec = self.embedder.encode([query])
        entry = CacheEntry(
            entry_id=f"cache_{len(self.entries) + 1:05d}",
            tenant_id=tenant_id,
            query=query,
            answer=answer,
            slots=extract_constrained_slots(query),
        )
        self.index.add(vec)
        self.entries.append(entry)
        if self.persist_path:
            self.save()
        return entry

    def lookup(
        self,
        query: str,
        tenant_id: str = "default",
        threshold: Optional[float] = None,
    ) -> CacheLookupResult:
        """Search FAISS for a high-similarity match and verify constrained slots."""
        started = time.perf_counter()
        active_threshold = threshold if threshold is not None else self.similarity_threshold

        if not self.entries:
            return CacheLookupResult(
                hit=False,
                similarity_score=0.0,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )

        vec = self.embedder.encode([query])
        top_k = min(len(self.entries), 10)
        scores, indices = self.index.search(vec, top_k)

        best_sim = 0.0
        blocked_reason: Optional[str] = None
        blocked_query: Optional[str] = None
        blocked_sim = 0.0

        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.entries):
                continue
            entry = self.entries[int(idx)]
            if entry.tenant_id != tenant_id:
                continue

            sim = float(np.clip(raw_score, 0.0, 1.0))
            if sim > best_sim:
                best_sim = sim

            if sim < active_threshold:
                continue

            compatible, mismatch_reason = verify_slot_compatibility(query, entry.query)
            if compatible:
                return CacheLookupResult(
                    hit=True,
                    answer=entry.answer,
                    matched_query=entry.query,
                    similarity_score=round(sim, 4),
                    blocked_by_slot_verifier=False,
                    mismatch_reason=None,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
                )

            if blocked_reason is None:
                blocked_reason = mismatch_reason
                blocked_query = entry.query
                blocked_sim = sim

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if blocked_reason is not None:
            return CacheLookupResult(
                hit=False,
                matched_query=blocked_query,
                similarity_score=round(blocked_sim, 4),
                blocked_by_slot_verifier=True,
                mismatch_reason=blocked_reason,
                latency_ms=latency_ms,
            )

        return CacheLookupResult(
            hit=False,
            similarity_score=round(best_sim, 4),
            blocked_by_slot_verifier=False,
            latency_ms=latency_ms,
        )

    def save(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [entry.model_dump(mode="json") for entry in self.entries]
        self.persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.persist_path or not self.persist_path.exists():
            return
        raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.entries = [CacheEntry.model_validate(item) for item in raw]
        if self.entries:
            vecs = self.embedder.encode([e.query for e in self.entries])
            self.index.add(vecs)
