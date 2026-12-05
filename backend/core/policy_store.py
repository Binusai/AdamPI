"""SQLite Telemetry Ledger and Safe-Prior LinUCB Online Preference Adapter."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field

from backend.core.budget_controller import TaskPerformanceStats
from backend.core.compiler import COST_NORM_REF_USD, LATENCY_NORM_REF_MS
from backend.core.ir_schema import CandidatePlan, ExecutionIR, RiskLevel, TaskType
from backend.core.security_guard import compute_audit_hash

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "neuroroute.db"
)

ARM_IDS = ("fast_only", "rag_fast", "tool_assisted", "heavy_verified")
CONTEXT_DIM = 6

# Informative prior weight vectors over:
# [len_norm, has_math, has_doc, risk_norm, alpha_cost, beta_latency]
_INFORMATIVE_PRIORS: dict[str, list[float]] = {
    "fast_only": [0.10, -0.25, -0.20, -0.35, 0.35, 0.25],
    "rag_fast": [0.15, -0.05, 0.45, 0.10, 0.15, 0.10],
    "tool_assisted": [0.10, 0.55, -0.05, 0.05, 0.20, 0.10],
    "heavy_verified": [0.25, 0.10, 0.20, 0.55, -0.45, -0.25],
}


class ExecutionRecord(BaseModel):
    """Persisted telemetry row for an executed request."""

    request_id: str
    query: str
    task_type: str
    risk_level: str
    selected_plan: str
    escalated: bool
    cache_hit: bool
    slot_blocked: bool
    prompt_tokens: int
    cached_tokens: int
    thinking_tokens: int
    visible_output_tokens: int
    actual_cost_usd: float
    baseline_cost_usd: float
    latency_ms: float
    confidence_score: float
    verification_passed: bool
    reward: float
    timestamp: str
    original_input_tokens: int = 0
    compressed_input_tokens: int = 0
    compression_savings_usd: float = 0.0
    max_output_tokens_allocated: int = 1024
    model_calls_count: int = 0
    tool_calls_count: int = 0
    estimated_cost_usd: float = 0.0
    cost_per_verified_answer_usd: Optional[float] = None
    run_mode: str = "neuroroute"
    security_redactions: int = 0
    audit_hash: str = ""


class WalletTokenSummary(BaseModel):
    """Live API token wallet & cost telemetry summary."""

    wallet_limit_tokens: int
    total_tokens_used: int
    remaining_tokens: int
    total_cost_usd: float
    neuroroute_tokens_used: int
    neuroroute_cost_usd: float
    raw_tokens_used: int
    raw_cost_usd: float
    total_requests: int
    security_redactions_total: int


class ArmPolicyState(BaseModel):
    """Inspectable state for a single LinUCB candidate-plan arm."""

    arm_id: str
    pull_count: int
    total_reward: float
    avg_reward: float
    theta_weights: list[float] = Field(default_factory=list)


class PolicyStateSummary(BaseModel):
    """Full inspectable state of the SafeLinUCB adapter."""

    arms: list[ArmPolicyState]
    total_executions: int
    cumulative_actual_cost_usd: float
    cumulative_baseline_cost_usd: float
    cumulative_savings_usd: float


def build_context_vector(ir: ExecutionIR) -> np.ndarray:
    """Build 6-dim normalized context vector x from ExecutionIR."""
    len_norm = min(1.0, len(ir.raw_query) / 300.0)
    has_math = 1.0 if ir.task_type == TaskType.MATH_DATA else 0.0
    has_doc = 1.0 if ir.task_type in (TaskType.DOC_QA, TaskType.MULTI_STEP) else 0.0
    risk_map = {RiskLevel.LOW: 0.1, RiskLevel.MEDIUM: 0.5, RiskLevel.HIGH: 1.0}
    risk_norm = risk_map[ir.risk_level]
    alpha_w = ir.constraints.alpha_cost_weight
    beta_w = ir.constraints.beta_latency_weight
    return np.array(
        [len_norm, has_math, has_doc, risk_norm, alpha_w, beta_w],
        dtype=np.float64,
    )


class SafeLinUCB:
    """Constrained, informative-prior LinUCB preference adapter backed by SQLite."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.arms: dict[str, dict[str, Any]] = {}
        self._init_db()
        self._load_or_init_arms()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    selected_plan TEXT NOT NULL,
                    escalated INTEGER NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    slot_blocked INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    thinking_tokens INTEGER NOT NULL,
                    visible_output_tokens INTEGER NOT NULL,
                    actual_cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    confidence_score REAL NOT NULL,
                    verification_passed INTEGER NOT NULL,
                    reward REAL NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS linucb_arms (
                    arm_id TEXT PRIMARY KEY,
                    pull_count INTEGER NOT NULL,
                    total_reward REAL NOT NULL,
                    a_matrix_json TEXT NOT NULL,
                    b_vector_json TEXT NOT NULL
                )
                """
            )
            # Backward-compatible schema migration for VQ-IBC columns
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(execution_records)").fetchall()
            }
            migrations = {
                "original_input_tokens": "INTEGER NOT NULL DEFAULT 0",
                "compressed_input_tokens": "INTEGER NOT NULL DEFAULT 0",
                "compression_savings_usd": "REAL NOT NULL DEFAULT 0.0",
                "max_output_tokens_allocated": "INTEGER NOT NULL DEFAULT 1024",
                "model_calls_count": "INTEGER NOT NULL DEFAULT 0",
                "tool_calls_count": "INTEGER NOT NULL DEFAULT 0",
                "estimated_cost_usd": "REAL NOT NULL DEFAULT 0.0",
                "cost_per_verified_answer_usd": "REAL",
                "run_mode": "TEXT NOT NULL DEFAULT 'neuroroute'",
                "security_redactions": "INTEGER NOT NULL DEFAULT 0",
                "audit_hash": "TEXT NOT NULL DEFAULT ''",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE execution_records ADD COLUMN {col_name} {col_def}"
                    )
            conn.commit()

    def _default_arm_state(self, arm_id: str) -> dict[str, Any]:
        return {
            "pull_count": 0,
            "total_reward": 0.0,
            "A": np.eye(CONTEXT_DIM, dtype=np.float64),
            "b": np.array(_INFORMATIVE_PRIORS[arm_id], dtype=np.float64),
        }

    def _load_or_init_arms(self) -> None:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM linucb_arms").fetchall()
            existing = {row["arm_id"]: row for row in rows}
            for arm_id in ARM_IDS:
                if arm_id in existing:
                    row = existing[arm_id]
                    self.arms[arm_id] = {
                        "pull_count": int(row["pull_count"]),
                        "total_reward": float(row["total_reward"]),
                        "A": np.array(json.loads(row["a_matrix_json"]), dtype=np.float64),
                        "b": np.array(json.loads(row["b_vector_json"]), dtype=np.float64),
                    }
                else:
                    state = self._default_arm_state(arm_id)
                    self.arms[arm_id] = state
                    conn.execute(
                        """
                        INSERT INTO linucb_arms (arm_id, pull_count, total_reward, a_matrix_json, b_vector_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            arm_id,
                            0,
                            0.0,
                            json.dumps(state["A"].tolist()),
                            json.dumps(state["b"].tolist()),
                        ),
                    )
            conn.commit()

    def select_plan(self, ir: ExecutionIR) -> tuple[ExecutionIR, dict[str, Any]]:
        """Score feasible plans using SafeLinUCB + Compiler U(P) without violating constraints."""
        x = build_context_vector(ir)
        all_candidates: list[CandidatePlan] = [ir.selected_plan, *ir.counterfactual_plans]
        feasible = [p for p in all_candidates if p.feasible]
        if not feasible:
            return ir, {"bandit_applied": False, "reason": "No feasible candidates"}

        # Exploration strictly restricted to LOW-risk queries; zero exploration on HIGH risk
        if ir.risk_level == RiskLevel.LOW:
            ucb_alpha = 0.15
        elif ir.risk_level == RiskLevel.MEDIUM:
            ucb_alpha = 0.05
        else:
            ucb_alpha = 0.0

        arm_scores: dict[str, float] = {}
        with self._lock:
            for plan in feasible:
                arm = self.arms.get(plan.plan_id)
                if arm is None:
                    arm_scores[plan.plan_id] = plan.utility_score
                    continue
                a_inv = np.linalg.inv(arm["A"])
                theta = a_inv @ arm["b"]
                mean_pred = float(theta @ x)
                explore = float(ucb_alpha * np.sqrt(max(0.0, float(x @ a_inv @ x))))
                ucb_score = mean_pred + explore
                # Blend informative compiler utility with bounded bandit adaptation
                blended = round((0.75 * plan.utility_score) + (0.25 * ucb_score), 6)
                arm_scores[plan.plan_id] = blended

        best_plan = max(feasible, key=lambda p: arm_scores[p.plan_id])
        if best_plan.plan_id == ir.selected_plan.plan_id:
            return ir, {
                "bandit_applied": True,
                "ucb_alpha": ucb_alpha,
                "selected_arm": best_plan.plan_id,
                "arm_scores": arm_scores,
            }

        # Reorder selected vs counterfactual cleanly if bandit prefers another feasible arm
        new_counterfactuals: list[CandidatePlan] = []
        for plan in all_candidates:
            if plan.plan_id == best_plan.plan_id:
                continue
            reason = plan.rejection_reason
            if plan.feasible:
                reason = (
                    f"Lower SafeLinUCB blended score ({arm_scores.get(plan.plan_id, plan.utility_score):.4f} "
                    f"vs selected '{best_plan.plan_id}' at {arm_scores[best_plan.plan_id]:.4f})."
                )
            new_counterfactuals.append(plan.model_copy(update={"rejection_reason": reason}))

        updated_ir = ir.model_copy(
            update={
                "selected_plan": best_plan.model_copy(update={"rejection_reason": None}),
                "counterfactual_plans": new_counterfactuals,
            }
        )
        return updated_ir, {
            "bandit_applied": True,
            "ucb_alpha": ucb_alpha,
            "selected_arm": best_plan.plan_id,
            "arm_scores": arm_scores,
        }

    def record_and_update(
        self,
        ir: ExecutionIR,
        actual_cost_usd: float,
        baseline_cost_usd: float,
        latency_ms: float,
        confidence_score: float,
        verification_passed: bool,
        escalated: bool,
        cache_hit: bool,
        slot_blocked: bool,
        prompt_tokens: int,
        cached_tokens: int,
        thinking_tokens: int,
        visible_output_tokens: int,
        original_input_tokens: int = 0,
        compressed_input_tokens: int = 0,
        compression_savings_usd: float = 0.0,
        max_output_tokens_allocated: int = 1024,
        model_calls_count: int = 1,
        tool_calls_count: int = 0,
        estimated_cost_usd: float = 0.0,
        abstained: bool = False,
        run_mode: str = "neuroroute",
        security_redactions: int = 0,
    ) -> dict[str, Any]:
        """Compute verified reward, safely update LinUCB, and persist VQ-IBC record."""
        norm_cost = min(1.0, actual_cost_usd / COST_NORM_REF_USD)
        norm_latency = min(1.0, latency_ms / LATENCY_NORM_REF_MS)

        if abstained or run_mode == "raw_baseline":
            # Never reinforce SafeLinUCB from unverified / abstained / raw baseline outputs
            reward = 0.0
            should_update_bandit = False
        elif not verification_passed:
            # Failed verification receives negative/zero penalty signal, never positive reward
            reward = round(min(0.0, confidence_score - 0.85) - (0.25 * norm_cost), 6)
            should_update_bandit = True
        else:
            quality_signal = confidence_score
            reward = round(
                quality_signal
                - (ir.constraints.alpha_cost_weight * norm_cost)
                - (ir.constraints.beta_latency_weight * norm_latency),
                6,
            )
            should_update_bandit = True

        cpva_usd = round(actual_cost_usd, 10) if verification_passed else None
        arm_id = ir.selected_plan.plan_id
        x = build_context_vector(ir)
        timestamp = datetime.now(timezone.utc).isoformat()
        audit_hash = compute_audit_hash(
            {
                "request_id": ir.request_id,
                "run_mode": run_mode,
                "actual_cost_usd": actual_cost_usd,
                "prompt_tokens": prompt_tokens,
                "visible_output_tokens": visible_output_tokens,
                "thinking_tokens": thinking_tokens,
                "timestamp": timestamp,
            }
        )

        with self._lock, self._connect() as conn:
            if should_update_bandit and arm_id in self.arms:
                arm = self.arms[arm_id]
                arm["A"] = arm["A"] + np.outer(x, x)
                arm["b"] = arm["b"] + (reward * x)
                arm["pull_count"] += 1
                arm["total_reward"] = round(arm["total_reward"] + reward, 6)

                conn.execute(
                    """
                    UPDATE linucb_arms
                    SET pull_count = ?, total_reward = ?, a_matrix_json = ?, b_vector_json = ?
                    WHERE arm_id = ?
                    """,
                    (
                        arm["pull_count"],
                        arm["total_reward"],
                        json.dumps(arm["A"].tolist()),
                        json.dumps(arm["b"].tolist()),
                        arm_id,
                    ),
                )

            conn.execute(
                """
                INSERT INTO execution_records (
                    request_id, query, task_type, risk_level, selected_plan,
                    escalated, cache_hit, slot_blocked, prompt_tokens, cached_tokens,
                    thinking_tokens, visible_output_tokens, actual_cost_usd,
                    baseline_cost_usd, latency_ms, confidence_score,
                    verification_passed, reward, timestamp,
                    original_input_tokens, compressed_input_tokens,
                    compression_savings_usd, max_output_tokens_allocated,
                    model_calls_count, tool_calls_count, estimated_cost_usd,
                    cost_per_verified_answer_usd, run_mode, security_redactions, audit_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ir.request_id,
                    ir.raw_query,
                    ir.task_type.value,
                    ir.risk_level.value,
                    arm_id,
                    int(escalated),
                    int(cache_hit),
                    int(slot_blocked),
                    prompt_tokens,
                    cached_tokens,
                    thinking_tokens,
                    visible_output_tokens,
                    actual_cost_usd,
                    baseline_cost_usd,
                    latency_ms,
                    confidence_score,
                    int(verification_passed),
                    reward,
                    timestamp,
                    original_input_tokens,
                    compressed_input_tokens,
                    compression_savings_usd,
                    max_output_tokens_allocated,
                    model_calls_count,
                    tool_calls_count,
                    estimated_cost_usd,
                    cpva_usd,
                    run_mode,
                    security_redactions,
                    audit_hash,
                ),
            )
            conn.commit()

        return {
            "arm_updated": arm_id if should_update_bandit else None,
            "bandit_learned_verified_only": verification_passed and not abstained,
            "reward": reward,
            "pull_count": self.arms[arm_id]["pull_count"] if arm_id in self.arms else 0,
            "cost_per_verified_answer_usd": cpva_usd,
            "audit_hash": audit_hash,
        }

    def get_task_performance_stats(
        self, task_type: str, risk_level: str
    ) -> TaskPerformanceStats:
        """Aggregate verified outcome statistics for VQ-IBC feedback."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(verification_passed), 0) AS verified_runs,
                    COALESCE(SUM(escalated), 0) AS esc_runs,
                    AVG(CASE WHEN verification_passed = 1 THEN actual_cost_usd END) AS avg_cpva
                FROM execution_records
                WHERE task_type = ? AND risk_level = ?
                """,
                (task_type, risk_level),
            ).fetchone()
        total = int(row["total_runs"] or 0)
        verified = int(row["verified_runs"] or 0)
        esc = int(row["esc_runs"] or 0)
        avg_cpva = float(row["avg_cpva"]) if row["avg_cpva"] is not None else None
        return TaskPerformanceStats(
            task_type=task_type,
            risk_level=risk_level,
            total_runs=total,
            verified_runs=verified,
            verified_pass_rate=round(verified / total, 4) if total > 0 else 1.0,
            escalation_rate=round(esc / total, 4) if total > 0 else 0.0,
            avg_cost_per_verified_usd=round(avg_cpva, 8) if avg_cpva is not None else None,
        )

    def get_recent_executions(self, limit: int = 25) -> list[ExecutionRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM execution_records ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            ExecutionRecord(
                request_id=r["request_id"],
                query=r["query"],
                task_type=r["task_type"],
                risk_level=r["risk_level"],
                selected_plan=r["selected_plan"],
                escalated=bool(r["escalated"]),
                cache_hit=bool(r["cache_hit"]),
                slot_blocked=bool(r["slot_blocked"]),
                prompt_tokens=int(r["prompt_tokens"]),
                cached_tokens=int(r["cached_tokens"]),
                thinking_tokens=int(r["thinking_tokens"]),
                visible_output_tokens=int(r["visible_output_tokens"]),
                actual_cost_usd=float(r["actual_cost_usd"]),
                baseline_cost_usd=float(r["baseline_cost_usd"]),
                latency_ms=float(r["latency_ms"]),
                confidence_score=float(r["confidence_score"]),
                verification_passed=bool(r["verification_passed"]),
                reward=float(r["reward"]),
                timestamp=r["timestamp"],
                original_input_tokens=int(r["original_input_tokens"] or 0),
                compressed_input_tokens=int(r["compressed_input_tokens"] or 0),
                compression_savings_usd=float(r["compression_savings_usd"] or 0.0),
                max_output_tokens_allocated=int(r["max_output_tokens_allocated"] or 1024),
                model_calls_count=int(r["model_calls_count"] or 0),
                tool_calls_count=int(r["tool_calls_count"] or 0),
                estimated_cost_usd=float(r["estimated_cost_usd"] or 0.0),
                cost_per_verified_answer_usd=(
                    float(r["cost_per_verified_answer_usd"])
                    if r["cost_per_verified_answer_usd"] is not None
                    else None
                ),
                run_mode=str(r["run_mode"] or "neuroroute"),
                security_redactions=int(r["security_redactions"] or 0),
                audit_hash=str(r["audit_hash"] or ""),
            )
            for r in rows
        ]

    def record_raw_baseline_execution(
        self,
        request_id: str,
        query: str,
        model_used: str,
        prompt_tokens: int,
        visible_output_tokens: int,
        thinking_tokens: int,
        actual_cost_usd: float,
        latency_ms: float,
        security_redactions: int = 0,
    ) -> str:
        """Persist a Raw Baseline (Without NeuroRoute) run to SQLite without altering LinUCB."""
        timestamp = datetime.now(timezone.utc).isoformat()
        audit_hash = compute_audit_hash(
            {
                "request_id": request_id,
                "run_mode": "raw_baseline",
                "actual_cost_usd": actual_cost_usd,
                "prompt_tokens": prompt_tokens,
                "visible_output_tokens": visible_output_tokens,
                "thinking_tokens": thinking_tokens,
                "timestamp": timestamp,
            }
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_records (
                    request_id, query, task_type, risk_level, selected_plan,
                    escalated, cache_hit, slot_blocked, prompt_tokens, cached_tokens,
                    thinking_tokens, visible_output_tokens, actual_cost_usd,
                    baseline_cost_usd, latency_ms, confidence_score,
                    verification_passed, reward, timestamp,
                    original_input_tokens, compressed_input_tokens,
                    compression_savings_usd, max_output_tokens_allocated,
                    model_calls_count, tool_calls_count, estimated_cost_usd,
                    cost_per_verified_answer_usd, run_mode, security_redactions, audit_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    query,
                    "RAW_DIRECT",
                    "UNVERIFIED",
                    f"raw:{model_used}",
                    0,
                    0,
                    0,
                    prompt_tokens,
                    0,
                    thinking_tokens,
                    visible_output_tokens,
                    actual_cost_usd,
                    actual_cost_usd,
                    latency_ms,
                    0.0,
                    0,
                    0.0,
                    timestamp,
                    prompt_tokens,
                    prompt_tokens,
                    0.0,
                    1024,
                    1,
                    0,
                    actual_cost_usd,
                    None,
                    "raw_baseline",
                    security_redactions,
                    audit_hash,
                ),
            )
            conn.commit()
        return audit_hash

    def get_wallet_token_summary(
        self, wallet_limit_tokens: int = 100_000
    ) -> WalletTokenSummary:
        """Compute live token usage, remaining wallet quota, and Raw vs NeuroRoute totals."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS cnt,
                    COALESCE(SUM(prompt_tokens + visible_output_tokens + thinking_tokens), 0) AS total_tok,
                    COALESCE(SUM(actual_cost_usd), 0.0) AS total_cost,
                    COALESCE(SUM(CASE WHEN run_mode = 'raw_baseline' THEN (prompt_tokens + visible_output_tokens + thinking_tokens) ELSE 0 END), 0) AS raw_tok,
                    COALESCE(SUM(CASE WHEN run_mode = 'raw_baseline' THEN actual_cost_usd ELSE 0.0 END), 0.0) AS raw_cost,
                    COALESCE(SUM(CASE WHEN run_mode != 'raw_baseline' THEN (prompt_tokens + visible_output_tokens + thinking_tokens) ELSE 0 END), 0) AS nr_tok,
                    COALESCE(SUM(CASE WHEN run_mode != 'raw_baseline' THEN actual_cost_usd ELSE 0.0 END), 0.0) AS nr_cost,
                    COALESCE(SUM(security_redactions), 0) AS redactions
                FROM execution_records
                """
            ).fetchone()
        total_tok = int(row["total_tok"] or 0)
        return WalletTokenSummary(
            wallet_limit_tokens=wallet_limit_tokens,
            total_tokens_used=total_tok,
            remaining_tokens=max(0, wallet_limit_tokens - total_tok),
            total_cost_usd=round(float(row["total_cost"] or 0.0), 8),
            neuroroute_tokens_used=int(row["nr_tok"] or 0),
            neuroroute_cost_usd=round(float(row["nr_cost"] or 0.0), 8),
            raw_tokens_used=int(row["raw_tok"] or 0),
            raw_cost_usd=round(float(row["raw_cost"] or 0.0), 8),
            total_requests=int(row["cnt"] or 0),
            security_redactions_total=int(row["redactions"] or 0),
        )

    def get_policy_state(self) -> PolicyStateSummary:
        with self._lock, self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS cnt,
                    COALESCE(SUM(actual_cost_usd), 0.0) AS sum_actual,
                    COALESCE(SUM(baseline_cost_usd), 0.0) AS sum_base
                FROM execution_records
                """
            ).fetchone()

            arms_out: list[ArmPolicyState] = []
            for arm_id in ARM_IDS:
                arm = self.arms[arm_id]
                theta = np.linalg.inv(arm["A"]) @ arm["b"]
                pulls = int(arm["pull_count"])
                total_r = float(arm["total_reward"])
                arms_out.append(
                    ArmPolicyState(
                        arm_id=arm_id,
                        pull_count=pulls,
                        total_reward=round(total_r, 6),
                        avg_reward=round(total_r / pulls, 6) if pulls > 0 else 0.0,
                        theta_weights=[round(float(v), 4) for v in theta.tolist()],
                    )
                )

        sum_actual = float(agg["sum_actual"])
        sum_base = float(agg["sum_base"])
        return PolicyStateSummary(
            arms=arms_out,
            total_executions=int(agg["cnt"]),
            cumulative_actual_cost_usd=round(sum_actual, 8),
            cumulative_baseline_cost_usd=round(sum_base, 8),
            cumulative_savings_usd=round(max(0.0, sum_base - sum_actual), 8),
        )

    def reset(self) -> None:
        """Reset all LinUCB arms to informative priors and clear execution history."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM execution_records")
            conn.execute("DELETE FROM linucb_arms")
            for arm_id in ARM_IDS:
                state = self._default_arm_state(arm_id)
                self.arms[arm_id] = state
                conn.execute(
                    """
                    INSERT INTO linucb_arms (arm_id, pull_count, total_reward, a_matrix_json, b_vector_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        arm_id,
                        0,
                        0.0,
                        json.dumps(state["A"].tolist()),
                        json.dumps(state["b"].tolist()),
                    ),
                )
            conn.commit()
