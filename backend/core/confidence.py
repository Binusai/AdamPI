"""Evidence-Based Confidence & Verification Engine (never LLM self-reported)."""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from backend.core.ir_schema import RiskLevel
from backend.core.python_sandbox import SandboxResult
from backend.core.rag_engine import RetrievedChunk

_NUMBER_EXTRACT_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-zA-Z0-9\-]{4,}")
_ERROR_MARKERS = (
    "traceback (most recent call last)",
    "runtimeerror:",
    "valueerror:",
    "http 400",
    "http 500",
    "internal server error",
    "failed to generate",
)
_STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "been", "they", "their",
    "there", "what", "when", "where", "which", "while", "about", "would",
    "could", "should", "into", "over", "under", "only", "also", "more",
    "than", "such", "some", "most", "each", "both", "will", "does", "must",
    "your", "here", "based", "result", "answer", "query",
}


class Verdict(str, Enum):
    """Deterministic verification verdict governing escalation or abstention."""

    PASS = "PASS"
    ESCALATE = "ESCALATE"
    ABSTAIN = "ABSTAIN"


class ConfidenceReport(BaseModel):
    """Verifiable evidence breakdown and escalation decision.

    Note: overall_score is an evidence-weighted heuristic score (0.0 to 1.0)
    intended for gating and telemetry until calibrated against held-out labels.
    """

    signals: dict[str, float] = Field(default_factory=dict)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    verdict: Verdict
    failure_evidence: list[str] = Field(default_factory=list)


def _extract_floats(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUMBER_EXTRACT_RE.findall(text):
        cleaned = raw.rstrip("%").replace(",", "")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def _numbers_match(expected: float, candidates: list[float]) -> bool:
    tol = max(0.02, abs(expected) * 0.005)
    rounded_2 = round(expected, 2)
    rounded_1 = round(expected, 1)
    rounded_0 = round(expected, 0)
    for val in candidates:
        if (
            abs(val - expected) <= tol
            or abs(val - rounded_2) <= 0.015
            or abs(val - rounded_1) <= 0.06
            or abs(val - rounded_0) <= 0.51
        ):
            return True
    return False


class ConfidenceEngine:
    """Computes deterministic verification signals without asking an LLM its confidence."""

    def evaluate(
        self,
        query: str,
        answer: str,
        risk_level: RiskLevel,
        sandbox_result: Optional[SandboxResult] = None,
        rag_chunks: Optional[list[RetrievedChunk]] = None,
        expected_rag: bool = False,
        budget_exhausted: bool = False,
    ) -> ConfidenceReport:
        signals: dict[str, float] = {}
        failure_evidence: list[str] = []

        clean_answer = answer.strip()
        lower_answer = clean_answer.lower()

        # 1. Structural & Coherence Check
        has_error_marker = any(marker in lower_answer for marker in _ERROR_MARKERS)
        if len(clean_answer) < 8 or has_error_marker:
            signals["schema_structural_check"] = 0.0
            failure_evidence.append(
                "Response failed structural check (empty, truncated, or contains raw error text)."
            )
        else:
            signals["schema_structural_check"] = 1.0

        # 2. Deterministic Python Sandbox Numeric Verification
        hard_numeric_failure = False
        sandbox_expected_num: Optional[float] = None
        if sandbox_result is not None:
            if (
                sandbox_result.success
                and isinstance(sandbox_result.result, (int, float))
                and not isinstance(sandbox_result.result, bool)
            ):
                sandbox_expected_num = float(sandbox_result.result)
                answer_nums = _extract_floats(clean_answer)
                if _numbers_match(sandbox_expected_num, answer_nums):
                    signals["python_numeric_check"] = 1.0
                else:
                    signals["python_numeric_check"] = 0.0
                    hard_numeric_failure = True
                    failure_evidence.append(
                        f"Numeric mismatch: Python sandbox computed {sandbox_expected_num:g} "
                        f"for '{sandbox_result.expression}', but model output reported "
                        f"{answer_nums if answer_nums else 'no numeric value'}."
                    )
            elif not sandbox_result.success:
                signals["python_numeric_check"] = 0.4
                failure_evidence.append(
                    f"Python sandbox execution failed ({sandbox_result.error}); "
                    "arithmetic unverified."
                )

        # 3. RAG Grounding Verification
        if rag_chunks is not None or expected_rag:
            chunks = rag_chunks or []
            if not chunks:
                signals["rag_grounding_score"] = 0.2
                failure_evidence.append(
                    "No supporting knowledge-base chunks met retrieval threshold."
                )
            else:
                corpus_text = " ".join(
                    f"{c.title} {' '.join(c.entities)} {c.content}" for c in chunks
                ).lower()
                corpus_words = {
                    w for w in _WORD_RE.findall(corpus_text) if w not in _STOPWORDS
                }
                answer_words = {
                    w for w in _WORD_RE.findall(lower_answer) if w not in _STOPWORDS
                }

                # Check entity/keyword overlap
                if answer_words:
                    overlap = len(answer_words & corpus_words) / min(len(answer_words), 12)
                    word_score = min(1.0, overlap)
                else:
                    word_score = 0.0

                # Check numeric grounding against retrieved chunks (+ sandbox result if present)
                corpus_nums = _extract_floats(corpus_text)
                if sandbox_expected_num is not None:
                    corpus_nums.append(sandbox_expected_num)
                query_nums = _extract_floats(query)
                corpus_nums.extend(query_nums)

                ans_nums = _extract_floats(clean_answer)
                if ans_nums:
                    grounded_nums = sum(
                        1 for n in ans_nums if _numbers_match(n, corpus_nums)
                    )
                    num_ground_ratio = grounded_nums / len(ans_nums)
                    if num_ground_ratio < 0.5 and risk_level == RiskLevel.HIGH:
                        failure_evidence.append(
                            "High-risk response contains numeric figures not grounded in retrieved chunks."
                        )
                else:
                    num_ground_ratio = 0.85

                rag_score = round(0.65 * word_score + 0.35 * num_ground_ratio, 4)
                signals["rag_grounding_score"] = rag_score
                if rag_score < 0.35:
                    failure_evidence.append(
                        f"Low RAG grounding overlap ({rag_score:.2f}) between answer and retrieved evidence."
                    )

        # 4. Risk Policy Check
        if risk_level == RiskLevel.HIGH:
            rag_ok = signals.get("rag_grounding_score", 0.0) >= 0.45
            num_ok = signals.get("python_numeric_check", 1.0) >= 0.99
            policy_score = 1.0 if (rag_ok and num_ok and signals["schema_structural_check"] > 0) else 0.35
            signals["risk_policy_check"] = policy_score
            if policy_score < 0.5:
                failure_evidence.append(
                    "High-risk policy check failed: insufficient evidence grounding for compliance/finance/legal query."
                )
        else:
            signals["risk_policy_check"] = 1.0 if signals["schema_structural_check"] > 0 else 0.0

        # Weighted heuristic combination
        weights = {
            "schema_structural_check": 0.25,
            "python_numeric_check": 0.35,
            "rag_grounding_score": 0.25,
            "risk_policy_check": 0.15,
        }
        total_w = sum(weights[k] for k in signals if k in weights)
        overall_score = (
            sum(signals[k] * weights[k] for k in signals if k in weights) / total_w
            if total_w > 0
            else 0.0
        )
        if hard_numeric_failure:
            overall_score = min(overall_score, 0.35)
        overall_score = round(max(0.0, min(1.0, overall_score)), 4)

        if budget_exhausted:
            verdict = Verdict.ABSTAIN
        elif (
            signals["schema_structural_check"] == 0.0
            or hard_numeric_failure
            or (risk_level == RiskLevel.HIGH and overall_score < 0.72)
            or overall_score < 0.58
        ):
            verdict = Verdict.ESCALATE
        else:
            verdict = Verdict.PASS

        return ConfidenceReport(
            signals=signals,
            overall_score=overall_score,
            verdict=verdict,
            failure_evidence=failure_evidence,
        )
