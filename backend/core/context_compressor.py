"""Cache-Safe Dynamic Context Compression Engine for NeuroRoute VQ-IBC.

Operates strictly on dynamic conversation history and retrieved context in the
request tail—NEVER mutating static system instructions, sorted tool schemas,
or static domain prefixes that power Gemini implicit prefix caching.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from backend.core.embedder import SharedEmbedder
from backend.core.pricing import get_model_profile
from backend.core.provider_adapter import estimate_tokens
from backend.core.semantic_cache import ConstrainedSlots, extract_constrained_slots

_CONSTRAINT_RE = re.compile(
    r"\b(must|only|never|not|exclude|except|require|required|mandatory|"
    r"budget|max|cap|limit|deadline|policy|rule|compliance|constraint|approve|decided|decision)\b",
    re.IGNORECASE,
)
_BOILERPLATE_RE = re.compile(
    r"^(?:thanks!?|thank you!?|ok|okay|got it|sure|sounds good|hello|hi|hey|"
    r"please let me know if you need anything else\.?|as an ai[^\.]*\.)\s*$",
    re.IGNORECASE,
)
_REDUNDANT_FILLER_RE = re.compile(
    r"\b(?:please note that|just to clarify|for your information|as previously mentioned|"
    r"in order to be completely clear|kindly be advised that)\s*,?\s*",
    re.IGNORECASE,
)


class ConversationTurn(BaseModel):
    """Single conversational turn in dynamic history."""

    role: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class CompressionReport(BaseModel):
    """Auditable telemetry and preservation report for dynamic context compression."""

    original_tokens: int = Field(..., ge=0)
    compressed_tokens: int = Field(..., ge=0)
    compression_pct: float = Field(..., ge=0.0, le=100.0)
    estimated_cost_saved_usd: float = Field(..., ge=0.0)
    preserved_critical_info: bool
    fallback_triggered: bool = False
    turns_original: int = 0
    turns_retained_verbatim: int = 0
    turns_summarized: int = 0
    turns_dropped: int = 0
    preserved_slots: dict[str, list[str]] = Field(default_factory=dict)
    decisions: list[str] = Field(default_factory=list)
    compressed_context_text: str = ""


_DISCOURSE_NON_ENTITIES = {
    "hi", "hello", "hey", "thanks", "thank", "okay", "ok", "sure", "yes", "no",
    "just", "hope", "important", "understood", "reminder", "note", "by", "way",
    "earlier", "please", "kindly", "keep", "also", "friday", "monday", "tuesday",
    "wednesday", "thursday", "saturday", "sunday",
}


def _extract_critical_slots(text: str) -> ConstrainedSlots:
    """Extract numbers, periods/dates, negations, and entities for strict preservation."""
    slots = extract_constrained_slots(text)
    filtered_entities = {
        e for e in slots.entities if e not in _DISCOURSE_NON_ENTITIES
    }
    return ConstrainedSlots(
        numbers=slots.numbers,
        dates_periods=slots.dates_periods,
        negations=slots.negations,
        entities=filtered_entities,
    )


def _has_critical_information(text: str) -> bool:
    slots = _extract_critical_slots(text)
    if slots.numbers or slots.dates_periods or slots.negations or slots.entities:
        return True
    return bool(_CONSTRAINT_RE.search(text))


def _slots_preserved(source_text: str, compressed_text: str) -> tuple[bool, list[str]]:
    """Verify every critical slot in source_text remains intact in compressed_text."""
    src = _extract_critical_slots(source_text)
    dst = _extract_critical_slots(compressed_text)

    missing: list[str] = []
    for label, s_set, d_set in (
        ("numbers", src.numbers, dst.numbers),
        ("dates_periods", src.dates_periods, dst.dates_periods),
        ("negations", src.negations, dst.negations),
        ("entities", src.entities, dst.entities),
    ):
        diff = sorted(s_set - d_set)
        if diff:
            missing.append(f"{label}: {diff}")

    return len(missing) == 0, missing


def _strip_safe_fillers(text: str) -> str:
    cleaned = _REDUNDANT_FILLER_RE.sub("", text).strip()
    return re.sub(r"\s{2,}", " ", cleaned)


class ContextCompressionEngine:
    """Compresses dynamic conversation history while strictly preserving critical invariants."""

    def __init__(self, embedder: Optional[SharedEmbedder] = None) -> None:
        self.embedder = embedder or SharedEmbedder.get_instance()

    def compress_dynamic_context(
        self,
        query: str,
        conversation_history: Optional[list[ConversationTurn | dict[str, str]]] = None,
        extra_context_blocks: Optional[list[str]] = None,
        target_budget_tokens: int = 900,
        recent_turns_to_keep: int = 2,
        model_name: str = "gemini-2.5-flash-lite",
        relevance_threshold: float = 0.22,
    ) -> CompressionReport:
        """Compress dynamic history & context blocks without touching static prefixes.

        Falls back automatically to original context if critical slots cannot be
        verified as preserved.
        """
        turns: list[ConversationTurn] = []
        for item in conversation_history or []:
            if isinstance(item, ConversationTurn):
                turns.append(item)
            else:
                role = str(item.get("role", "user")).strip() or "user"
                content = str(item.get("content", "")).strip()
                if content:
                    turns.append(ConversationTurn(role=role, content=content))

        blocks = [b.strip() for b in (extra_context_blocks or []) if b and b.strip()]

        if not turns and not blocks:
            return CompressionReport(
                original_tokens=0,
                compressed_tokens=0,
                compression_pct=0.0,
                estimated_cost_saved_usd=0.0,
                preserved_critical_info=True,
                decisions=["No dynamic conversation history supplied; compression bypassed."],
                compressed_context_text="",
            )

        original_parts: list[str] = [f"{t.role}: {t.content}" for t in turns] + blocks
        original_text = "\n".join(original_parts)
        original_tokens = estimate_tokens(original_text)
        profile = get_model_profile(model_name)

        decisions: list[str] = []

        # 1. Exact duplicate removal across turns and blocks
        seen_normalized: set[str] = set()
        deduped_turns: list[ConversationTurn] = []
        duplicate_count = 0
        for turn in turns:
            norm_turn = re.sub(r"\s+", " ", turn.content.strip().lower())
            sig = f"{turn.role.lower()}::{norm_turn}"
            if sig in seen_normalized:
                duplicate_count += 1
                continue
            seen_normalized.add(sig)
            deduped_turns.append(turn)

        deduped_blocks: list[str] = []
        for blk in blocks:
            norm_blk = re.sub(r"\s+", " ", blk.lower())
            sig = f"blk::{norm_blk}"
            if sig in seen_normalized:
                duplicate_count += 1
                continue
            seen_normalized.add(sig)
            deduped_blocks.append(blk)

        if duplicate_count > 0:
            decisions.append(f"Removed {duplicate_count} exact duplicate dynamic turn/block(s).")

        # If already comfortably within budget and no duplicates, keep verbatim
        deduped_text = "\n".join(
            [f"{t.role}: {t.content}" for t in deduped_turns] + deduped_blocks
        )
        if estimate_tokens(deduped_text) <= target_budget_tokens and duplicate_count == 0:
            slots = _extract_critical_slots(original_text)
            return CompressionReport(
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                compression_pct=0.0,
                estimated_cost_saved_usd=0.0,
                preserved_critical_info=True,
                turns_original=len(turns),
                turns_retained_verbatim=len(turns),
                preserved_slots={
                    "numbers": sorted(slots.numbers),
                    "dates_periods": sorted(slots.dates_periods),
                    "negations": sorted(slots.negations),
                    "entities": sorted(slots.entities),
                },
                decisions=[
                    f"Dynamic context ({original_tokens} tokens) within budget ({target_budget_tokens}); kept verbatim."
                ],
                compressed_context_text=original_text,
            )

        # 2. Split recent turns (always retained) vs older turns (eligible for filtering/summary)
        keep_recent = max(1, recent_turns_to_keep) if deduped_turns else 0
        recent_turns = deduped_turns[-keep_recent:] if keep_recent else []
        older_turns = deduped_turns[:-keep_recent] if keep_recent else []

        # Score older turns by semantic similarity to current query using SharedEmbedder
        sims: list[float] = []
        if older_turns:
            q_vec = self.embedder.encode_one(query)
            turn_vecs = self.embedder.encode([t.content for t in older_turns])
            raw_sims = np.dot(turn_vecs, q_vec)
            sims = [float(np.clip(s, -1.0, 1.0)) for s in raw_sims]

        retained_older_lines: list[str] = []
        summarized_clauses: list[str] = []
        dropped_count = 0
        summarized_count = 0

        for idx, turn in enumerate(older_turns):
            cleaned = _strip_safe_fillers(turn.content)
            # Drop pure conversational pleasantries with zero critical information
            if _BOILERPLATE_RE.match(cleaned) and not _has_critical_information(cleaned):
                dropped_count += 1
                continue

            sim = sims[idx] if idx < len(sims) else 0.0
            has_crit = _has_critical_information(cleaned)

            if sim >= relevance_threshold or has_crit:
                if has_crit and len(cleaned) > 180 and sim < relevance_threshold:
                    # Extractively condense while keeping every sentence with critical slots/constraints
                    sentences = re.split(r"(?<=[\.\!\?])\s+", cleaned)
                    pinned = [
                        s.strip()
                        for s in sentences
                        if s.strip() and _has_critical_information(s)
                    ]
                    if pinned:
                        summarized_clauses.append(
                            f"{turn.role}: {' '.join(pinned)}"
                        )
                        summarized_count += 1
                    else:
                        retained_older_lines.append(f"{turn.role}: {cleaned}")
                else:
                    retained_older_lines.append(f"{turn.role}: {cleaned}")
            else:
                dropped_count += 1

        if dropped_count > 0:
            decisions.append(
                f"Pruned {dropped_count} irrelevant/boilerplate older turn(s) below relevance {relevance_threshold:.2f}."
            )
        if summarized_count > 0:
            decisions.append(
                f"Created rolling extractive summary for {summarized_count} older turn(s) preserving all critical slots."
            )

        # Clean safe fillers in recent turns and deduped blocks while preserving critical slots
        recent_lines = [
            f"{t.role}: {_strip_safe_fillers(t.content)}" for t in recent_turns
        ]
        cleaned_blocks = [_strip_safe_fillers(b) for b in deduped_blocks]

        compressed_sections: list[str] = []
        if summarized_clauses:
            compressed_sections.append(
                "[Rolling History Summary]\n" + "\n".join(summarized_clauses)
            )
        if retained_older_lines:
            compressed_sections.append(
                "[Relevant Prior Turns]\n" + "\n".join(retained_older_lines)
            )
        if recent_lines:
            compressed_sections.append(
                "[Recent Conversation]\n" + "\n".join(recent_lines)
            )
        if cleaned_blocks:
            compressed_sections.append("\n".join(cleaned_blocks))

        compressed_text = "\n\n".join(compressed_sections).strip()

        # 3. Critical Information Preservation Verification Gate
        # Check preservation against turns that had critical info (or entire source when constraints exist)
        pinned_source_parts = [
            f"{t.role}: {t.content}"
            for t in deduped_turns
            if _has_critical_information(t.content)
        ] + deduped_blocks
        critical_source = "\n".join(pinned_source_parts)
        preserved, missing = _slots_preserved(critical_source, compressed_text)

        if not preserved:
            # Safety fallback: never silently lose critical numbers, dates, entities, or negations
            slots_orig = _extract_critical_slots(original_text)
            decisions.append(
                f"Preservation gate triggered fallback to original context (missing slots: {'; '.join(missing)})."
            )
            return CompressionReport(
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                compression_pct=0.0,
                estimated_cost_saved_usd=0.0,
                preserved_critical_info=True,
                fallback_triggered=True,
                turns_original=len(turns),
                turns_retained_verbatim=len(turns),
                turns_summarized=0,
                turns_dropped=0,
                preserved_slots={
                    "numbers": sorted(slots_orig.numbers),
                    "dates_periods": sorted(slots_orig.dates_periods),
                    "negations": sorted(slots_orig.negations),
                    "entities": sorted(slots_orig.entities),
                },
                decisions=decisions,
                compressed_context_text=original_text,
            )

        compressed_tokens = estimate_tokens(compressed_text)
        # Never return a "compressed" representation that is longer than original
        if compressed_tokens >= original_tokens:
            compressed_text = original_text
            compressed_tokens = original_tokens
            compression_pct = 0.0
            saved_usd = 0.0
            decisions.append("Compression yielded no net token reduction; kept original dynamic context.")
        else:
            compression_pct = round(
                ((original_tokens - compressed_tokens) / original_tokens) * 100.0, 2
            )
            saved_tokens = original_tokens - compressed_tokens
            saved_usd = round(
                (saved_tokens / 1_000_000.0) * profile.input_cost_per_1m, 10
            )
            decisions.append(
                f"Compressed dynamic context by {compression_pct:.1f}% ({original_tokens} -> {compressed_tokens} tokens, saving ~${saved_usd:.6f})."
            )

        slots_kept = _extract_critical_slots(compressed_text)
        return CompressionReport(
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_pct=compression_pct,
            estimated_cost_saved_usd=saved_usd,
            preserved_critical_info=True,
            fallback_triggered=False,
            turns_original=len(turns),
            turns_retained_verbatim=len(recent_turns) + len(retained_older_lines),
            turns_summarized=summarized_count,
            turns_dropped=dropped_count,
            preserved_slots={
                "numbers": sorted(slots_kept.numbers),
                "dates_periods": sorted(slots_kept.dates_periods),
                "negations": sorted(slots_kept.negations),
                "entities": sorted(slots_kept.entities),
            },
            decisions=decisions,
            compressed_context_text=compressed_text,
        )
