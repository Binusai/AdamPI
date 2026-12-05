"""Verified-Quality Adaptive Inference Budget Controller (VQ-IBC).

Centralized, explainable policy engine allocating per-request compute and
monetary budgets across input context, generation-safe thinking effort,
output tokens, tool calls, verification, and escalation reserves to minimize
Cost per Correctly Verified Answer (CPVA).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from backend.core.ir_schema import ExecutionIR, NodeType, RiskLevel, TaskType
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import build_thinking_config, estimate_tokens


class TaskPerformanceStats(BaseModel):
    """Historical verified outcome summary for a (task_type, risk_level) cohort."""

    task_type: str
    risk_level: str
    total_runs: int = 0
    verified_runs: int = 0
    verified_pass_rate: float = 1.0
    escalation_rate: float = 0.0
    avg_cost_per_verified_usd: Optional[float] = None


class ResourceBudget(BaseModel):
    """Complete 7-part resource allocation plan for a single inference request."""

    # A. Input Context Budget
    input_context_budget_tokens: int = Field(..., ge=64)
    max_history_turns: int = Field(..., ge=0)
    rag_top_k: int = Field(..., ge=0)

    # B. Thinking Budget (Model-Generation-Aware)
    target_model: str
    thinking_effort: str
    thinking_param: dict[str, int | str] = Field(default_factory=dict)
    estimated_thinking_tokens: int = Field(..., ge=0)

    # C. Output Token Budget
    max_output_tokens: int = Field(..., ge=64)

    # D. Tool-Call Budget
    max_tool_calls: int = Field(..., ge=0)
    tool_top_k: int = Field(..., ge=1)
    allow_python_sandbox: bool = True

    # E. Verification Budget
    verification_required: bool = True
    min_confidence_threshold: float = Field(..., ge=0.0, le=1.0)

    # F. Escalation Budget
    allow_escalation: bool = True
    escalation_model: str = "gemini-4-neon"
    escalation_reserve_usd: float = Field(..., ge=0.0)

    # G. Total Monetary Budget
    total_monetary_budget_usd: Optional[float] = None
    estimated_total_cost_usd: float = Field(..., ge=0.0)

    # Explainability & Metadata
    complexity_tier: str
    historical_adjustment_applied: bool = False
    decisions: list[str] = Field(default_factory=list)


class VerifiedQualityMetrics(BaseModel):
    """Per-request Verified-Quality Cost Optimization telemetry summary."""

    estimated_cost_usd: float
    actual_cost_usd: float
    compression_savings_usd: float = 0.0
    model_calls_count: int = 0
    tool_calls_count: int = 0
    verification_passed: bool
    escalated: bool
    cost_per_verified_answer_usd: Optional[float] = None
    measurement_status: str = "VERIFIED"


class AdaptiveBudgetController:
    """Allocates explainable inference budgets conditioned on task, risk, preference, and history."""

    def __init__(
        self,
        default_fast_model: str = "gemini-2.5-flash-lite",
        default_heavy_model: str = "gemini-4-neon",
    ) -> None:
        self.default_fast_model = default_fast_model
        self.default_heavy_model = default_heavy_model

    def allocate(
        self,
        ir: ExecutionIR,
        force_model: Optional[str] = None,
        history_tokens: int = 0,
        historical_stats: Optional[TaskPerformanceStats] = None,
    ) -> ResourceBudget:
        """Compute a unified 7-dimension ResourceBudget for the compiled ExecutionIR."""
        alpha = ir.constraints.alpha_cost_weight
        task = ir.task_type
        risk = ir.risk_level
        max_cost = ir.constraints.max_cost_usd

        # Resolve target model from compiled DAG (unless explicitly forced)
        llm_nodes = [
            n
            for n in ir.selected_plan.nodes
            if n.node_type in (NodeType.FAST_LLM, NodeType.HEAVY_LLM)
        ]
        if force_model:
            target_model = get_model_profile(force_model).model_name
        elif llm_nodes and llm_nodes[0].model_tier:
            target_model = get_model_profile(llm_nodes[0].model_tier).model_name
        else:
            target_model = (
                self.default_heavy_model
                if risk == RiskLevel.HIGH
                else self.default_fast_model
            )

        profile = get_model_profile(target_model)
        decisions: list[str] = []

        # Base policy table by (TaskType, RiskLevel)
        if task == TaskType.SIMPLE_QA and risk == RiskLevel.LOW:
            complexity_tier = "simple"
            input_budget = 512
            max_history_turns = 2
            rag_top_k = 0
            base_output = 256
            thinking_effort = "low"
            max_tool_calls = 1  # semantic cache only
            tool_top_k = 1
            allow_sandbox = False
            verification_required = False
            min_conf = 0.58
        elif task == TaskType.MATH_DATA:
            complexity_tier = "deterministic_math"
            input_budget = 768
            max_history_turns = 3
            rag_top_k = 1
            base_output = 384
            thinking_effort = "low"  # Python sandbox handles arithmetic deterministically
            max_tool_calls = 3
            tool_top_k = 2
            allow_sandbox = True
            verification_required = True
            min_conf = 0.65
        elif task == TaskType.DOC_QA:
            complexity_tier = "grounded_rag"
            input_budget = 1400
            max_history_turns = 4
            rag_top_k = 3
            base_output = 512
            thinking_effort = (
                "medium" if (alpha < 0.5 or len(ir.raw_query) > 95) else "low"
            )
            max_tool_calls = 3
            tool_top_k = 3
            allow_sandbox = False
            verification_required = True
            min_conf = 0.65
        elif task == TaskType.MULTI_STEP:
            complexity_tier = "complex_multi_step"
            input_budget = 2200
            max_history_turns = 6
            rag_top_k = 4
            base_output = 896
            thinking_effort = "high" if alpha <= 0.35 else "medium"
            max_tool_calls = 4
            tool_top_k = 3
            allow_sandbox = True
            verification_required = True
            min_conf = 0.68
        else:  # HIGH_RISK_ADVICE or HIGH risk
            complexity_tier = "high_risk_rigorous"
            input_budget = 2800
            max_history_turns = 8
            rag_top_k = 4
            base_output = 1024
            # Fast grounded tier uses MEDIUM reasoning unless Max-Accuracy or HEAVY_LLM is selected
            thinking_effort = (
                "high"
                if (alpha <= 0.30 or profile.tier == "heavy")
                else "medium"
            )
            max_tool_calls = 4
            tool_top_k = 4
            allow_sandbox = True
            verification_required = True
            min_conf = 0.75

        decisions.append(
            f"Classified as {task.value} ({risk.value} risk, tier={complexity_tier}) under alpha={alpha:.2f}."
        )

        # Frugal vs. Max-Accuracy tuning (NEVER weakens mandatory HIGH-risk verification)
        if alpha >= 0.75:
            input_budget = max(384, int(input_budget * 0.75))
            base_output = max(160, int(base_output * 0.75))
            if risk != RiskLevel.HIGH and thinking_effort == "high":
                thinking_effort = "medium"
            decisions.append(
                f"Frugal preference (alpha={alpha:.2f}) tightened input budget to {input_budget} tokens and max output to {base_output} tokens."
            )
        elif alpha <= 0.25:
            input_budget = int(input_budget * 1.25)
            base_output = min(2048, int(base_output * 1.25))
            if task in (TaskType.DOC_QA, TaskType.MULTI_STEP, TaskType.HIGH_RISK_ADVICE):
                thinking_effort = "high"
            decisions.append(
                f"Max-Accuracy preference (alpha={alpha:.2f}) expanded output budget to {base_output} tokens and thinking effort to {thinking_effort.upper()}."
            )

        if risk == RiskLevel.HIGH:
            verification_required = True
            rag_top_k = max(3, rag_top_k)
            decisions.append(
                "High-risk policy lock: mandatory RAG grounding and evidence verification cannot be bypassed."
            )

        # Historical outcome feedback from SafeLinUCB / SQLite (verified outcomes only)
        hist_adjusted = False
        if historical_stats is not None and historical_stats.total_runs >= 3:
            if (
                historical_stats.verified_pass_rate < 0.85
                or historical_stats.escalation_rate > 0.25
            ):
                hist_adjusted = True
                if thinking_effort == "low":
                    thinking_effort = "medium"
                elif thinking_effort == "medium":
                    thinking_effort = "high"
                rag_top_k = min(5, rag_top_k + 1)
                verification_required = True
                decisions.append(
                    f"Historical feedback adjusted budget upward: prior pass rate {historical_stats.verified_pass_rate * 100:.0f}% "
                    f"over {historical_stats.total_runs} runs triggered higher thinking ({thinking_effort.upper()}) and RAG top_k={rag_top_k}."
                )
            elif (
                historical_stats.verified_pass_rate >= 0.95
                and risk == RiskLevel.LOW
                and historical_stats.total_runs >= 5
            ):
                hist_adjusted = True
                base_output = max(160, int(base_output * 0.85))
                decisions.append(
                    f"Historical feedback trimmed max output to {base_output} tokens after {historical_stats.verified_pass_rate * 100:.0f}% verified pass rate."
                )

        # Model-generation-aware thinking parameter (respects 2.5 vs 3.x/4.x contracts)
        thinking_param = build_thinking_config(profile.model_name, thinking_effort)
        if profile.thinking_mode == "level" and thinking_effort == "low":
            decisions.append(
                f"{profile.model_name} (gen {profile.generation}) does not support zero thinking; clamped to thinking_level=LOW."
            )
        else:
            decisions.append(
                f"Selected generation-safe thinking config {thinking_param} for {profile.model_name}."
            )

        if thinking_effort == "high":
            est_thinking_tokens = 384
        elif thinking_effort == "medium":
            est_thinking_tokens = 128
        else:
            est_thinking_tokens = 0

        # Escalation reserve & total monetary budget check
        est_heavy_escalation_cost = calculate_exact_cost_usd(
            model_name=self.default_heavy_model,
            prompt_tokens=1500,
            cached_tokens=0,
            visible_output_tokens=min(base_output, 320),
            thinking_tokens=384,
        )

        est_primary_input = estimate_tokens(ir.raw_query) + min(
            history_tokens, input_budget
        ) + (rag_top_k * 110) + 180
        est_primary_output = min(base_output, 220)
        est_primary_cost = calculate_exact_cost_usd(
            model_name=profile.model_name,
            prompt_tokens=est_primary_input,
            cached_tokens=0,
            visible_output_tokens=est_primary_output,
            thinking_tokens=est_thinking_tokens,
        )

        if max_cost is not None and (est_primary_cost + est_heavy_escalation_cost) > max_cost:
            allow_escalation = False
            escalation_reserve = 0.0
            decisions.append(
                f"Hard budget cap (${max_cost:.6f}) leaves insufficient room for heavy escalation (~${est_heavy_escalation_cost:.6f}); ABSTAIN guardrail armed."
            )
        else:
            allow_escalation = True
            escalation_reserve = (
                est_heavy_escalation_cost
                if (verification_required or risk != RiskLevel.LOW)
                else 0.0
            )
            if escalation_reserve > 0:
                decisions.append(
                    f"Reserved ${escalation_reserve:.6f} escalation budget for evidence-based verification recovery."
                )

        estimated_total_cost = round(est_primary_cost + (0.0 if risk == RiskLevel.LOW else 0.0), 10)

        return ResourceBudget(
            input_context_budget_tokens=input_budget,
            max_history_turns=max_history_turns,
            rag_top_k=rag_top_k,
            target_model=profile.model_name,
            thinking_effort=thinking_effort,
            thinking_param=thinking_param,
            estimated_thinking_tokens=est_thinking_tokens,
            max_output_tokens=base_output,
            max_tool_calls=max_tool_calls,
            tool_top_k=tool_top_k,
            allow_python_sandbox=allow_sandbox,
            verification_required=verification_required,
            min_confidence_threshold=min_conf,
            allow_escalation=allow_escalation,
            escalation_model=self.default_heavy_model,
            escalation_reserve_usd=round(escalation_reserve, 8),
            total_monetary_budget_usd=max_cost,
            estimated_total_cost_usd=estimated_total_cost,
            complexity_tier=complexity_tier,
            historical_adjustment_applied=hist_adjusted,
            decisions=decisions,
        )
