"""Request Analyzer and Multi-Objective ExecutionIR Compiler."""

from __future__ import annotations

import re
import uuid
from typing import Optional

from backend.core.ir_schema import (
    CandidatePlan,
    DAGNode,
    ExecutionIR,
    NodeType,
    RequestConstraints,
    RiskLevel,
    TaskType,
)
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import estimate_tokens

COST_NORM_REF_USD = 0.020
LATENCY_NORM_REF_MS = 4000.0

_MATH_PATTERN = re.compile(
    r"(\d+\s*[\+\-\*/%\^]\s*\d+)|"
    r"\b(calculate|compute|percentage|percent|ratio|sum|average|mean|median|std|"
    r"margin|growth|variance|compound\s+interest|total)\b",
    re.IGNORECASE,
)
_DOC_PATTERN = re.compile(
    r"\b(policy|policies|document|doc|refund|sla|contract|terms|handbook|"
    r"guideline|manual|according to|clause|warranty|section|limit|cap|uptime|"
    r"credit|rate\s+limit|rpm|revenue|arr|payout|transfer|mumbai|bengaluru|"
    r"delhi|singapore|london|q1|q2|q3|pci|rbi|mas|fca|starter|enterprise|sovereign)\b",
    re.IGNORECASE,
)
_HIGH_RISK_PATTERN = re.compile(
    r"\b(legal|lawsuit|liability|compliance|regulatory|medical|diagnosis|dosage|"
    r"prescription|fiduciary|tax audit|sec filing|clinical|investment advice|"
    r"sanctions|safeguarding|counsel)\b",
    re.IGNORECASE,
)
_MULTI_STEP_PATTERN = re.compile(
    r"\b(compare|contrast|step by step|analyze|evaluate|tradeoff|trade-off|"
    r"synthesize|plan|strategy|diagnose|and then|furthermore)\b",
    re.IGNORECASE,
)


def analyze_request(raw_query: str) -> tuple[TaskType, RiskLevel, list[str]]:
    """Classify task type, risk level, and required capabilities from query features."""
    text = raw_query.strip()
    if not text:
        raise ValueError("Query cannot be empty")

    has_high_risk = bool(_HIGH_RISK_PATTERN.search(text))
    has_math = bool(_MATH_PATTERN.search(text))
    has_doc = bool(_DOC_PATTERN.search(text))
    has_multi_step = bool(_MULTI_STEP_PATTERN.search(text)) or len(text) > 220 or text.count("?") >= 2

    if has_high_risk:
        risk_level = RiskLevel.HIGH
        task_type = TaskType.HIGH_RISK_ADVICE
        caps = ["retrieval", "heavy_reasoning", "evidence_verification"]
    elif has_math:
        risk_level = RiskLevel.MEDIUM if has_multi_step else RiskLevel.LOW
        task_type = TaskType.MATH_DATA
        caps = ["python_sandbox", "arithmetic", "explanation", "numeric_verification"]
    elif has_doc:
        risk_level = RiskLevel.MEDIUM
        task_type = TaskType.DOC_QA
        caps = ["retrieval", "grounding_verification", "explanation"]
    elif has_multi_step:
        risk_level = RiskLevel.MEDIUM
        task_type = TaskType.MULTI_STEP
        caps = ["retrieval", "multi_step_reasoning", "evidence_verification"]
    else:
        risk_level = RiskLevel.LOW
        task_type = TaskType.SIMPLE_QA
        caps = ["text_generation"]

    return task_type, risk_level, caps


def _estimate_plan_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int,
) -> float:
    return calculate_exact_cost_usd(
        model_name=model_name,
        prompt_tokens=input_tokens,
        cached_tokens=0,
        visible_output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
    )


def _plan_profiles_for_task(
    task_type: TaskType,
    risk_level: RiskLevel,
    query_tokens: int,
) -> list[dict]:
    """Build baseline quality, cost, latency, and risk estimates for the 4 DAG archetypes."""
    fast_model = "gemini-2.5-flash-lite"
    heavy_model = "gemini-4-neon"
    fast_profile = get_model_profile(fast_model)
    heavy_profile = get_model_profile(heavy_model)

    base_prompt_tokens = 250 + query_tokens

    # Quality & risk priors conditioned on task archetype
    priors: dict[TaskType, dict[str, tuple[float, float]]] = {
        TaskType.SIMPLE_QA: {
            "fast_only": (0.89, 0.08),
            "rag_fast": (0.90, 0.06),
            "tool_assisted": (0.86, 0.08),
            "heavy_verified": (0.94, 0.03),
        },
        TaskType.DOC_QA: {
            "fast_only": (0.64, 0.42),
            "rag_fast": (0.93, 0.08),
            "tool_assisted": (0.68, 0.36),
            "heavy_verified": (0.96, 0.04),
        },
        TaskType.MATH_DATA: {
            "fast_only": (0.61, 0.45),
            "rag_fast": (0.67, 0.38),
            "tool_assisted": (0.95, 0.05),
            "heavy_verified": (0.93, 0.08),
        },
        TaskType.MULTI_STEP: {
            "fast_only": (0.66, 0.40),
            "rag_fast": (0.82, 0.22),
            "tool_assisted": (0.80, 0.24),
            "heavy_verified": (0.96, 0.05),
        },
        TaskType.HIGH_RISK_ADVICE: {
            "fast_only": (0.58, 0.65),
            "rag_fast": (0.79, 0.30),
            "tool_assisted": (0.72, 0.42),
            "heavy_verified": (0.96, 0.06),
        },
    }
    task_priors = priors[task_type]
    if risk_level == RiskLevel.HIGH:
        # Extra operational penalty on unverified fast_only for high-risk inputs
        q_fast, r_fast = task_priors["fast_only"]
        task_priors["fast_only"] = (q_fast, min(1.0, r_fast + 0.10))

    return [
        {
            "plan_id": "fast_only",
            "name": "Fast Direct Tier",
            "nodes": [
                DAGNode(
                    id="n1",
                    node_type=NodeType.CACHE_LOOKUP,
                    depends_on=[],
                    purpose="Check slot-verified semantic micro-cache",
                ),
                DAGNode(
                    id="n2",
                    node_type=NodeType.FAST_LLM,
                    depends_on=["n1"],
                    model_tier=fast_model,
                    thinking_setting="budget:0",
                    purpose="Generate direct low-latency response without hidden thinking burn",
                ),
            ],
            "quality": task_priors["fast_only"][0],
            "risk": task_priors["fast_only"][1],
            "cost": _estimate_plan_cost_usd(
                fast_model, base_prompt_tokens, output_tokens=160, thinking_tokens=0
            ),
            "latency": fast_profile.base_latency_ms + 15.0,
        },
        {
            "plan_id": "rag_fast",
            "name": "Grounded Retrieval + Fast Tier",
            "nodes": [
                DAGNode(
                    id="n1",
                    node_type=NodeType.CACHE_LOOKUP,
                    depends_on=[],
                    purpose="Check slot-verified semantic micro-cache",
                ),
                DAGNode(
                    id="n2",
                    node_type=NodeType.RAG_RETRIEVE,
                    depends_on=["n1"],
                    purpose="Retrieve top-k policy/document chunks from local FAISS store",
                ),
                DAGNode(
                    id="n3",
                    node_type=NodeType.FAST_LLM,
                    depends_on=["n2"],
                    model_tier=fast_model,
                    thinking_setting="budget:512",
                    purpose="Synthesize grounded answer from retrieved evidence",
                ),
                DAGNode(
                    id="n4",
                    node_type=NodeType.VERIFIER,
                    depends_on=["n2", "n3"],
                    purpose="Verify entity and numeric grounding against retrieved chunks",
                ),
            ],
            "quality": task_priors["rag_fast"][0],
            "risk": task_priors["rag_fast"][1],
            "cost": _estimate_plan_cost_usd(
                fast_model,
                base_prompt_tokens + 650,
                output_tokens=200,
                thinking_tokens=256,
            ),
            "latency": fast_profile.base_latency_ms + 180.0,
        },
        {
            "plan_id": "tool_assisted",
            "name": "Deterministic Sandbox + Fast Explanation",
            "nodes": [
                DAGNode(
                    id="n1",
                    node_type=NodeType.CACHE_LOOKUP,
                    depends_on=[],
                    purpose="Check slot-verified semantic micro-cache",
                ),
                DAGNode(
                    id="n2",
                    node_type=NodeType.PYTHON_SANDBOX,
                    depends_on=["n1"],
                    purpose="Execute arithmetic or structured data calculation deterministically",
                ),
                DAGNode(
                    id="n3",
                    node_type=NodeType.FAST_LLM,
                    depends_on=["n2"],
                    model_tier=fast_model,
                    thinking_setting="budget:0",
                    purpose="Explain verified sandbox calculation concisely",
                ),
                DAGNode(
                    id="n4",
                    node_type=NodeType.VERIFIER,
                    depends_on=["n2", "n3"],
                    purpose="Cross-check numeric consistency against sandbox output",
                ),
            ],
            "quality": task_priors["tool_assisted"][0],
            "risk": task_priors["tool_assisted"][1],
            "cost": _estimate_plan_cost_usd(
                fast_model,
                base_prompt_tokens + 200,
                output_tokens=160,
                thinking_tokens=0,
            ),
            "latency": fast_profile.base_latency_ms + 120.0,
        },
        {
            "plan_id": "heavy_verified",
            "name": "Grounded Heavy Reasoning + Verifier",
            "nodes": [
                DAGNode(
                    id="n1",
                    node_type=NodeType.CACHE_LOOKUP,
                    depends_on=[],
                    purpose="Check slot-verified semantic micro-cache",
                ),
                DAGNode(
                    id="n2",
                    node_type=NodeType.RAG_RETRIEVE,
                    depends_on=["n1"],
                    purpose="Retrieve relevant supporting evidence chunks",
                ),
                DAGNode(
                    id="n3",
                    node_type=NodeType.HEAVY_LLM,
                    depends_on=["n2"],
                    model_tier=heavy_model,
                    thinking_setting="level:HIGH",
                    purpose="Deep reasoning synthesis on Gemini 4 tier",
                ),
                DAGNode(
                    id="n4",
                    node_type=NodeType.VERIFIER,
                    depends_on=["n2", "n3"],
                    purpose="Verify schema, grounding, and risk constraints",
                ),
            ],
            "quality": task_priors["heavy_verified"][0],
            "risk": task_priors["heavy_verified"][1],
            "cost": _estimate_plan_cost_usd(
                heavy_model,
                base_prompt_tokens + 900,
                output_tokens=260,
                thinking_tokens=450,
            ),
            "latency": heavy_profile.base_latency_ms + 260.0,
        },
    ]


def compile_execution_ir(
    raw_query: str,
    constraints: Optional[RequestConstraints] = None,
    request_id: Optional[str] = None,
) -> ExecutionIR:
    """Compile a raw user query into a validated ExecutionIR with scored DAG plans."""
    active_constraints = constraints or RequestConstraints()
    task_type, risk_level, capabilities = analyze_request(raw_query)
    query_tokens = estimate_tokens(raw_query)
    specs = _plan_profiles_for_task(task_type, risk_level, query_tokens)

    scored_plans: list[CandidatePlan] = []
    for spec in specs:
        cost = round(float(spec["cost"]), 10)
        latency = round(float(spec["latency"]), 2)
        quality = float(spec["quality"])
        risk = float(spec["risk"])

        norm_cost = min(1.0, cost / COST_NORM_REF_USD)
        norm_latency = min(1.0, latency / LATENCY_NORM_REF_MS)
        utility = round(
            quality
            - (active_constraints.alpha_cost_weight * norm_cost)
            - (active_constraints.beta_latency_weight * norm_latency)
            - (active_constraints.gamma_risk_weight * risk),
            6,
        )

        rejection_reasons: list[str] = []
        if (
            active_constraints.max_cost_usd is not None
            and cost > active_constraints.max_cost_usd
        ):
            rejection_reasons.append(
                f"Exceeds max_cost_usd (${cost:.6f} > ${active_constraints.max_cost_usd:.6f})"
            )
        if (
            active_constraints.max_latency_ms is not None
            and latency > active_constraints.max_latency_ms
        ):
            rejection_reasons.append(
                f"Exceeds max_latency_ms ({latency:.0f}ms > {active_constraints.max_latency_ms}ms)"
            )

        feasible = len(rejection_reasons) == 0
        scored_plans.append(
            CandidatePlan(
                plan_id=spec["plan_id"],
                name=spec["name"],
                nodes=spec["nodes"],
                estimated_quality=quality,
                estimated_cost_usd=cost,
                estimated_latency_ms=latency,
                estimated_risk=risk,
                utility_score=utility,
                feasible=feasible,
                rejection_reason="; ".join(rejection_reasons) if rejection_reasons else None,
            )
        )

    feasible_plans = [p for p in scored_plans if p.feasible]
    if not feasible_plans:
        reasons = "; ".join(
            f"{p.plan_id}: {p.rejection_reason}" for p in scored_plans
        )
        raise ValueError(
            f"No feasible execution plan satisfies request constraints ({reasons})"
        )

    selected = max(feasible_plans, key=lambda p: p.utility_score)
    counterfactuals: list[CandidatePlan] = []
    for plan in scored_plans:
        if plan.plan_id == selected.plan_id:
            continue
        if not plan.feasible:
            counterfactuals.append(plan)
            continue

        reason = (
            f"Lower multi-objective utility ({plan.utility_score:.4f} vs selected "
            f"'{selected.plan_id}' at {selected.utility_score:.4f}) under "
            f"alpha={active_constraints.alpha_cost_weight:.2f}, "
            f"beta={active_constraints.beta_latency_weight:.2f}, "
            f"gamma={active_constraints.gamma_risk_weight:.2f}."
        )
        counterfactuals.append(plan.model_copy(update={"rejection_reason": reason}))

    return ExecutionIR(
        request_id=request_id or f"req_{uuid.uuid4().hex[:12]}",
        raw_query=raw_query,
        task_type=task_type,
        risk_level=risk_level,
        required_capabilities=capabilities,
        constraints=active_constraints,
        selected_plan=selected,
        counterfactual_plans=counterfactuals,
    )
