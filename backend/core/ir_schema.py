"""Typed Intermediate Representation (IR) and telemetry schemas for NeuroRoute."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NodeType(str, Enum):
    """Supported execution node primitives in a NeuroRoute DAG."""

    CACHE_LOOKUP = "CACHE_LOOKUP"
    RAG_RETRIEVE = "RAG_RETRIEVE"
    PYTHON_SANDBOX = "PYTHON_SANDBOX"
    FAST_LLM = "FAST_LLM"
    HEAVY_LLM = "HEAVY_LLM"
    VERIFIER = "VERIFIER"


class RiskLevel(str, Enum):
    """Operational and hallucination risk classification."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class TaskType(str, Enum):
    """Compiled task taxonomy produced by the Request Analyzer."""

    SIMPLE_QA = "SIMPLE_QA"
    DOC_QA = "DOC_QA"
    MATH_DATA = "MATH_DATA"
    MULTI_STEP = "MULTI_STEP"
    HIGH_RISK_ADVICE = "HIGH_RISK_ADVICE"


class DAGNode(BaseModel):
    """Single typed node within a candidate execution DAG."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    node_type: NodeType
    depends_on: list[str] = Field(default_factory=list)
    model_tier: Optional[str] = None
    thinking_setting: Optional[str] = None
    purpose: str = Field(..., min_length=1)


class RequestConstraints(BaseModel):
    """Multi-objective preference weights and hard execution bounds."""

    alpha_cost_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    beta_latency_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    gamma_risk_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    max_cost_usd: Optional[float] = Field(default=None, gt=0.0)
    max_latency_ms: Optional[int] = Field(default=None, gt=0)


class CachePrediction(BaseModel):
    """Pre-call prediction emitted by the Cache-Boundary Compiler."""

    model_name: str
    estimated_static_prefix_tokens: int = Field(..., ge=0)
    model_cache_floor_tokens: int = Field(..., ge=0)
    pruning_applied: bool
    pruning_decision_reason: str
    predicted_cache_hit: bool
    projected_cached_tokens: int = Field(..., ge=0)
    projected_input_cost_usd: float = Field(..., ge=0.0)
    naive_input_cost_usd: float = Field(..., ge=0.0)


class CandidatePlan(BaseModel):
    """Executable DAG candidate with multi-objective score and feasibility."""

    plan_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    nodes: list[DAGNode] = Field(..., min_length=1)
    estimated_quality: float = Field(..., ge=0.0, le=1.0)
    estimated_cost_usd: float = Field(..., ge=0.0)
    estimated_latency_ms: float = Field(..., ge=0.0)
    estimated_risk: float = Field(..., ge=0.0, le=1.0)
    utility_score: float
    feasible: bool
    rejection_reason: Optional[str] = None

    @model_validator(mode="after")
    def _validate_dag_references(self) -> "CandidatePlan":
        node_ids = [n.id for n in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError(f"Duplicate node IDs in plan '{self.plan_id}'")
        seen: set[str] = set()
        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in node_ids:
                    raise ValueError(
                        f"Node '{node.id}' depends on unknown node '{dep}'"
                    )
                if dep == node.id:
                    raise ValueError(f"Self-dependency on node '{node.id}'")
                if dep not in seen:
                    raise ValueError(
                        f"Nodes in plan '{self.plan_id}' must be topologically ordered: "
                        f"'{node.id}' depends on '{dep}' before it is defined"
                    )
            seen.add(node.id)
        return self


class ExecutionIR(BaseModel):
    """Validated Intermediate Representation of a compiled user request."""

    request_id: str = Field(..., min_length=1)
    raw_query: str = Field(..., min_length=1)
    task_type: TaskType
    risk_level: RiskLevel
    required_capabilities: list[str] = Field(default_factory=list)
    constraints: RequestConstraints
    selected_plan: CandidatePlan
    counterfactual_plans: list[CandidatePlan] = Field(default_factory=list)


class TelemetryReceipt(BaseModel):
    """Post-call billing telemetry separating measured values from simulation."""

    model_used: str
    thinking_param_sent: dict[str, Any] = Field(default_factory=dict)
    prompt_tokens: int = Field(..., ge=0)
    cached_tokens: int = Field(..., ge=0)
    uncached_input_tokens: int = Field(..., ge=0)
    visible_output_tokens: int = Field(..., ge=0)
    thinking_tokens: int = Field(..., ge=0)
    actual_cost_usd: float = Field(..., ge=0.0)
    latency_ms: float = Field(..., ge=0.0)
    cache_prediction: CachePrediction
    prediction_matched_telemetry: bool
    is_simulated: bool
