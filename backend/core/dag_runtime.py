"""Adaptive NetworkX DAG Execution Runtime with Automatic Escalation & Counterfactual Replay."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal, Optional

import networkx as nx
from pydantic import BaseModel, Field

from backend.core.budget_controller import (
    AdaptiveBudgetController,
    ResourceBudget,
    TaskPerformanceStats,
    VerifiedQualityMetrics,
)
from backend.core.confidence import ConfidenceEngine, ConfidenceReport, Verdict
from backend.core.context_compressor import (
    CompressionReport,
    ContextCompressionEngine,
    ConversationTurn,
)
from backend.core.ir_schema import (
    CachePrediction,
    ExecutionIR,
    NodeType,
    TelemetryReceipt,
)
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import (
    GeminiProviderAdapter,
    ProviderCallResult,
    estimate_tokens,
)
from backend.core.python_sandbox import SandboxResult, evaluate, extract_math_expression
from backend.core.rag_engine import (
    LocalRAGEngine,
    RetrievedChunk,
    ToolPruningResult,
    ToolSchemaRegistry,
)
from backend.core.semantic_cache import CacheLookupResult, EntityVerifiedSemanticCache


class NodeExecutionTrace(BaseModel):
    """Per-node execution trace recorded by the DAG runtime."""

    node_id: str
    node_type: NodeType
    status: Literal["COMPLETED", "SKIPPED", "FAILED", "ESCALATED"]
    latency_ms: float = 0.0
    detail: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActualExecutionSummary(BaseModel):
    """Measured metrics of the actually executed computational graph."""

    label: Literal["MEASURED"] = "MEASURED"
    plan_id: str
    models_used: list[str] = Field(default_factory=list)
    escalated: bool = False
    cache_hit: bool = False
    actual_cost_usd: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    visible_output_tokens: int = 0
    thinking_tokens: int = 0


class CounterfactualAlternative(BaseModel):
    """Estimated comparison path that was not executed."""

    label: Literal["ESTIMATED"] = "ESTIMATED"
    plan_id: str
    name: str
    estimated_cost_usd: float
    estimated_latency_ms: float
    estimated_quality: float
    feasible: bool
    compiler_explanation: str


class CounterfactualReplay(BaseModel):
    """Side-by-side Measured Actual Execution vs Estimated Counterfactuals."""

    actual_execution: ActualExecutionSummary
    alternatives: list[CounterfactualAlternative] = Field(default_factory=list)
    estimated_savings_vs_heavy_usd: float = 0.0
    estimated_savings_vs_heavy_pct: float = 0.0


class RuntimeExecutionResult(BaseModel):
    """Complete result returned by DAGRuntime.execute."""

    ir: ExecutionIR
    node_traces: list[NodeExecutionTrace]
    final_answer: str
    telemetry: TelemetryReceipt
    confidence: ConfidenceReport
    counterfactual_replay: CounterfactualReplay
    cache_lookup: Optional[CacheLookupResult] = None
    escalated: bool = False
    total_latency_ms: float = 0.0
    budget_allocation: Optional[ResourceBudget] = None
    compression_report: Optional[CompressionReport] = None
    verified_quality_metrics: Optional[VerifiedQualityMetrics] = None


def _thinking_effort_from_setting(setting: Optional[str]) -> str:
    if not setting:
        return "low"
    lower = setting.lower()
    if "xhigh" in lower:
        return "xhigh"
    if "high" in lower or "2048" in lower or "4096" in lower:
        return "high"
    if "medium" in lower or "512" in lower:
        return "medium"
    return "low"


def _synthesize_simulated_text(
    query: str,
    model_name: str,
    sandbox_result: Optional[SandboxResult],
    rag_chunks: list[RetrievedChunk],
) -> str:
    """Create grounded text ONLY when ProviderAdapter returned a simulated placeholder."""
    parts: list[str] = [f"[{model_name}]"]
    if sandbox_result is not None and sandbox_result.success:
        parts.append(
            f"Deterministic Python sandbox computed `{sandbox_result.expression}` = {sandbox_result.result}."
        )
    if rag_chunks:
        top = rag_chunks[0]
        parts.append(f"Grounded in {top.title}: {top.content}")
    if len(parts) == 1:
        parts.append(f"Compiled direct response for: {query}")
    return " ".join(parts)


class DAGRuntime:
    """Executes compiled ExecutionIR DAGs via NetworkX topological waves."""

    def __init__(
        self,
        semantic_cache: EntityVerifiedSemanticCache,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
        provider_adapter: GeminiProviderAdapter,
        confidence_engine: Optional[ConfidenceEngine] = None,
        fast_model: str = "gemini-2.5-flash-lite",
        heavy_model: str = "gemini-4-neon",
        budget_controller: Optional[AdaptiveBudgetController] = None,
        context_compressor: Optional[ContextCompressionEngine] = None,
    ) -> None:
        self.semantic_cache = semantic_cache
        self.rag_engine = rag_engine
        self.tool_registry = tool_registry
        self.provider_adapter = provider_adapter
        self.confidence_engine = confidence_engine or ConfidenceEngine()
        self.fast_model = fast_model
        self.heavy_model = heavy_model
        self.budget_controller = budget_controller or AdaptiveBudgetController(
            default_fast_model=fast_model,
            default_heavy_model=heavy_model,
        )
        self.context_compressor = context_compressor or ContextCompressionEngine(
            embedder=rag_engine.embedder
        )

    def _build_graph(self, ir: ExecutionIR) -> nx.DiGraph:
        graph = nx.DiGraph()
        for node in ir.selected_plan.nodes:
            graph.add_node(node.id, dag_node=node)
        for node in ir.selected_plan.nodes:
            for dep in node.depends_on:
                graph.add_edge(dep, node.id)
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError(f"Selected plan '{ir.selected_plan.plan_id}' is not a valid DAG")
        return graph

    async def execute(
        self,
        ir: ExecutionIR,
        tenant_id: str = "default",
        force_model: Optional[str] = None,
        include_static_context: bool = False,
        simulate: bool = False,
        cache_threshold: Optional[float] = None,
        conversation_history: Optional[list[ConversationTurn | dict[str, str]]] = None,
        budget_allocation: Optional[ResourceBudget] = None,
        enable_context_compression: bool = True,
        enable_budget_controller: bool = True,
        historical_stats: Optional[TaskPerformanceStats] = None,
        use_rag: bool = True,
    ) -> RuntimeExecutionResult:
        started = time.perf_counter()
        graph = self._build_graph(ir)
        generations = list(nx.topological_generations(graph))

        raw_history_text = "\n".join(
            f"{t.role if isinstance(t, ConversationTurn) else t.get('role', 'user')}: "
            f"{t.content if isinstance(t, ConversationTurn) else t.get('content', '')}"
            for t in (conversation_history or [])
        )
        history_tokens = estimate_tokens(raw_history_text)

        active_budget: Optional[ResourceBudget] = budget_allocation
        if enable_budget_controller and active_budget is None:
            active_budget = self.budget_controller.allocate(
                ir=ir,
                force_model=force_model,
                history_tokens=history_tokens,
                historical_stats=historical_stats,
            )

        compression_report: Optional[CompressionReport] = None
        if conversation_history:
            target_model_for_comp = (
                active_budget.target_model
                if active_budget
                else (force_model or self.fast_model)
            )
            if enable_context_compression:
                compression_report = self.context_compressor.compress_dynamic_context(
                    query=ir.raw_query,
                    conversation_history=conversation_history,
                    target_budget_tokens=(
                        active_budget.input_context_budget_tokens
                        if active_budget
                        else 900
                    ),
                    recent_turns_to_keep=(
                        active_budget.max_history_turns if active_budget else 2
                    ),
                    model_name=target_model_for_comp,
                )
            else:
                compression_report = CompressionReport(
                    original_tokens=history_tokens,
                    compressed_tokens=history_tokens,
                    compression_pct=0.0,
                    estimated_cost_saved_usd=0.0,
                    preserved_critical_info=True,
                    turns_original=len(conversation_history),
                    turns_retained_verbatim=len(conversation_history),
                    decisions=["Context compression disabled; kept full conversation history."],
                    compressed_context_text=raw_history_text,
                )

        traces: list[NodeExecutionTrace] = []
        cache_lookup_res: Optional[CacheLookupResult] = None
        rag_chunks: list[RetrievedChunk] = []
        pruning_res: Optional[ToolPruningResult] = None
        sandbox_res: Optional[SandboxResult] = None
        llm_results: list[ProviderCallResult] = []
        draft_answer: str = ""
        confidence_report: Optional[ConfidenceReport] = None
        short_circuited = False
        escalated = False
        tool_calls_count = 0
        expected_rag = use_rag and any(
            n.node_type == NodeType.RAG_RETRIEVE for n in ir.selected_plan.nodes
        )

        async def _run_node(node_id: str) -> None:
            nonlocal cache_lookup_res, rag_chunks, pruning_res, sandbox_res
            nonlocal draft_answer, confidence_report, short_circuited, tool_calls_count

            node = graph.nodes[node_id]["dag_node"]
            t0 = time.perf_counter()

            if node.node_type == NodeType.CACHE_LOOKUP:
                tool_calls_count += 1
                res = self.semantic_cache.lookup(
                    query=ir.raw_query,
                    tenant_id=tenant_id,
                    threshold=cache_threshold,
                )
                cache_lookup_res = res
                if res.hit and res.answer is not None:
                    short_circuited = True
                    draft_answer = res.answer
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="COMPLETED",
                            latency_ms=res.latency_ms,
                            detail=f"Semantic micro-cache HIT (sim={res.similarity_score:.4f}, $0.00)",
                            metadata=res.model_dump(),
                        )
                    )
                elif res.blocked_by_slot_verifier:
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="COMPLETED",
                            latency_ms=res.latency_ms,
                            detail=f"Slot verifier BLOCKED false cache hit: {res.mismatch_reason}",
                            metadata=res.model_dump(),
                        )
                    )
                else:
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="COMPLETED",
                            latency_ms=res.latency_ms,
                            detail=f"Cache MISS (best_sim={res.similarity_score:.4f})",
                            metadata=res.model_dump(),
                        )
                    )
                return

            if node.node_type == NodeType.RAG_RETRIEVE:
                tool_calls_count += 1
                tool_k = active_budget.tool_top_k if active_budget else 3
                if not use_rag:
                    pruning_res = self.tool_registry.prune_tools(ir.raw_query, top_k=tool_k)
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="SKIPPED",
                            latency_ms=0.0,
                            detail=(
                                f"Domain KB bypassed (universal chat mode); pruned tools "
                                f"({pruning_res.token_reduction_pct:.1f}% reduction)"
                            ),
                            metadata={
                                "chunk_ids": [],
                                "selected_tools": pruning_res.selected_tool_names,
                                "token_reduction_pct": pruning_res.token_reduction_pct,
                            },
                        )
                    )
                    return

                rag_k = max(1, active_budget.rag_top_k) if active_budget else 3
                rag_out = self.rag_engine.retrieve(ir.raw_query, top_k=rag_k)
                pruning_res = self.tool_registry.prune_tools(ir.raw_query, top_k=tool_k)
                rag_chunks = rag_out.chunks
                traces.append(
                    NodeExecutionTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        status="COMPLETED",
                        latency_ms=rag_out.latency_ms,
                        detail=(
                            f"Retrieved {len(rag_chunks)} chunks; pruned tools "
                            f"({pruning_res.token_reduction_pct:.1f}% reduction)"
                        ),
                        metadata={
                            "chunk_ids": [c.chunk_id for c in rag_chunks],
                            "selected_tools": pruning_res.selected_tool_names,
                            "token_reduction_pct": pruning_res.token_reduction_pct,
                        },
                    )
                )
                return

            if node.node_type == NodeType.PYTHON_SANDBOX:
                tool_calls_count += 1
                expr = extract_math_expression(ir.raw_query)
                if expr is None:
                    sandbox_res = SandboxResult(
                        success=False,
                        expression="",
                        error="No deterministic arithmetic expression extracted",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="FAILED",
                            latency_ms=sandbox_res.latency_ms,
                            detail=sandbox_res.error or "No expression extracted",
                            metadata=sandbox_res.model_dump(),
                        )
                    )
                else:
                    sandbox_res = evaluate(expr)
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="COMPLETED" if sandbox_res.success else "FAILED",
                            latency_ms=sandbox_res.latency_ms,
                            detail=(
                                f"Evaluated `{sandbox_res.expression}` -> {sandbox_res.result}"
                                if sandbox_res.success
                                else f"Sandbox error: {sandbox_res.error}"
                            ),
                            metadata=sandbox_res.model_dump(),
                        )
                    )
                return

            if node.node_type in (NodeType.FAST_LLM, NodeType.HEAVY_LLM):
                target_model = force_model or (
                    node.model_tier
                    or (self.heavy_model if node.node_type == NodeType.HEAVY_LLM else self.fast_model)
                )
                effort = (
                    active_budget.thinking_effort
                    if (active_budget and node.node_type == NodeType.FAST_LLM and not force_model)
                    else _thinking_effort_from_setting(node.thinking_setting)
                )
                max_out_tokens = active_budget.max_output_tokens if active_budget else 1024
                tool_k = active_budget.tool_top_k if active_budget else 3
                active_pruning = pruning_res or self.tool_registry.prune_tools(
                    ir.raw_query, top_k=tool_k
                )

                static_ctx = (
                    self.rag_engine.get_static_domain_reference()
                    if include_static_context
                    else ""
                )
                dynamic_parts: list[str] = []
                if compression_report and compression_report.compressed_context_text:
                    dynamic_parts.append(
                        f"[Conversation Context]:\n{compression_report.compressed_context_text}"
                    )
                dynamic_parts.append(ir.raw_query)
                if sandbox_res is not None and sandbox_res.success:
                    dynamic_parts.append(
                        f"[Verified Python Sandbox Result]: {sandbox_res.expression} = {sandbox_res.result}"
                    )
                if rag_chunks:
                    chunk_lines = "\n".join(
                        f"- ({c.chunk_id}) {c.title}: {c.content}" for c in rag_chunks
                    )
                    dynamic_parts.append(f"[Retrieved Policy Evidence]:\n{chunk_lines}")
                tail_prompt = "\n\n".join(dynamic_parts)

                call_res: ProviderCallResult = await asyncio.to_thread(
                    self.provider_adapter.call_model,
                    model_name=target_model,
                    system_instruction=(
                        "You are AdamPI, a helpful general-purpose AI assistant powered by the AdamPI adaptive inference runtime. "
                        "Always introduce yourself as AdamPI if greeted or asked who you are. "
                        "Use verified sandbox numbers and retrieved evidence faithfully when provided."
                    ),
                    all_tool_schemas=active_pruning.all_tools,
                    pruned_tool_schemas=active_pruning.pruned_tools,
                    static_context=static_ctx,
                    user_query=tail_prompt,
                    thinking_effort=effort,
                    max_output_tokens=max_out_tokens,
                    simulate=simulate,
                )
                llm_results.append(call_res)
                if call_res.text.startswith("[SIMULATED:"):
                    draft_answer = _synthesize_simulated_text(
                        query=ir.raw_query,
                        model_name=call_res.telemetry.model_used,
                        sandbox_result=sandbox_res,
                        rag_chunks=rag_chunks,
                    )
                else:
                    draft_answer = call_res.text

                traces.append(
                    NodeExecutionTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        status="COMPLETED",
                        latency_ms=call_res.telemetry.latency_ms,
                        detail=(
                            f"{call_res.telemetry.model_used} ({call_res.telemetry.thinking_param_sent}) "
                            f"cost=${call_res.telemetry.actual_cost_usd:.6f}, "
                            f"cached={call_res.telemetry.cached_tokens}"
                        ),
                        metadata={
                            "model_used": call_res.telemetry.model_used,
                            "thinking_param_sent": call_res.telemetry.thinking_param_sent,
                            "actual_cost_usd": call_res.telemetry.actual_cost_usd,
                            "cached_tokens": call_res.telemetry.cached_tokens,
                        },
                    )
                )
                return

            if node.node_type == NodeType.VERIFIER:
                confidence_report = self.confidence_engine.evaluate(
                    query=ir.raw_query,
                    answer=draft_answer,
                    risk_level=ir.risk_level,
                    sandbox_result=sandbox_res,
                    rag_chunks=rag_chunks if expected_rag or rag_chunks else None,
                    expected_rag=expected_rag,
                )
                traces.append(
                    NodeExecutionTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        status="COMPLETED" if confidence_report.verdict == Verdict.PASS else "FAILED",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        detail=(
                            f"Verdict={confidence_report.verdict.value} "
                            f"(score={confidence_report.overall_score:.2f})"
                        ),
                        metadata=confidence_report.model_dump(),
                    )
                )

        # Execute topological waves concurrently
        for wave in generations:
            if short_circuited:
                for nid in wave:
                    node = graph.nodes[nid]["dag_node"]
                    traces.append(
                        NodeExecutionTrace(
                            node_id=node.id,
                            node_type=node.node_type,
                            status="SKIPPED",
                            latency_ms=0.0,
                            detail="Skipped due to Entity-Verified Semantic Micro-Cache hit",
                        )
                    )
                continue

            await asyncio.gather(*(_run_node(nid) for nid in wave))

        # Handle cache short-circuit return
        if short_circuited:
            assert cache_lookup_res is not None
            total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            zero_pred = CachePrediction(
                model_name="semantic-micro-cache",
                estimated_static_prefix_tokens=0,
                model_cache_floor_tokens=0,
                pruning_applied=False,
                pruning_decision_reason="Served locally by Entity-Verified Semantic Micro-Cache before LLM call.",
                predicted_cache_hit=False,
                projected_cached_tokens=0,
                projected_input_cost_usd=0.0,
                naive_input_cost_usd=0.0,
            )
            zero_receipt = TelemetryReceipt(
                model_used="semantic-micro-cache",
                thinking_param_sent={},
                prompt_tokens=0,
                cached_tokens=0,
                uncached_input_tokens=0,
                visible_output_tokens=0,
                thinking_tokens=0,
                actual_cost_usd=0.0,
                latency_ms=cache_lookup_res.latency_ms,
                cache_prediction=zero_pred,
                prediction_matched_telemetry=True,
                is_simulated=False,
            )
            confidence_report = ConfidenceReport(
                signals={"semantic_cache_verified": 1.0, "schema_structural_check": 1.0},
                overall_score=1.0,
                verdict=Verdict.PASS,
                failure_evidence=[],
            )
            replay = self._build_counterfactual_replay(
                ir=ir,
                telemetry=zero_receipt,
                models_used=["semantic-micro-cache"],
                escalated=False,
                cache_hit=True,
                total_latency_ms=total_ms,
            )
            vq_metrics = VerifiedQualityMetrics(
                estimated_cost_usd=(
                    active_budget.estimated_total_cost_usd if active_budget else 0.0
                ),
                actual_cost_usd=0.0,
                compression_savings_usd=(
                    compression_report.estimated_cost_saved_usd if compression_report else 0.0
                ),
                model_calls_count=0,
                tool_calls_count=tool_calls_count,
                verification_passed=True,
                escalated=False,
                cost_per_verified_answer_usd=0.0,
                measurement_status="VERIFIED",
            )
            return RuntimeExecutionResult(
                ir=ir,
                node_traces=traces,
                final_answer=draft_answer,
                telemetry=zero_receipt,
                confidence=confidence_report,
                counterfactual_replay=replay,
                cache_lookup=cache_lookup_res,
                escalated=False,
                total_latency_ms=total_ms,
                budget_allocation=active_budget,
                compression_report=compression_report,
                verified_quality_metrics=vq_metrics,
            )

        # Ensure ConfidenceEngine always runs even if selected plan had no VERIFIER node
        if confidence_report is None:
            confidence_report = self.confidence_engine.evaluate(
                query=ir.raw_query,
                answer=draft_answer,
                risk_level=ir.risk_level,
                sandbox_result=sandbox_res,
                rag_chunks=rag_chunks if expected_rag or rag_chunks else None,
                expected_rag=expected_rag,
            )

        # Automatic Escalation with Hard Cost Budget Guardrail
        if confidence_report.verdict == Verdict.ESCALATE:
            spent_so_far = sum(r.telemetry.actual_cost_usd for r in llm_results)
            esc_model = force_model or self.heavy_model
            est_heavy_cost = calculate_exact_cost_usd(
                model_name=esc_model,
                prompt_tokens=1500,
                cached_tokens=0,
                visible_output_tokens=220,
                thinking_tokens=450,
            )
            max_budget = ir.constraints.max_cost_usd

            if max_budget is not None and (spent_so_far + est_heavy_cost) > max_budget:
                traces.append(
                    NodeExecutionTrace(
                        node_id="heavy_escalation",
                        node_type=NodeType.HEAVY_LLM,
                        status="SKIPPED",
                        latency_ms=0.0,
                        detail=(
                            f"Escalation blocked by hard max_cost_usd guardrail "
                            f"(${spent_so_far:.6f} + est ${est_heavy_cost:.6f} > ${max_budget:.6f})"
                        ),
                    )
                )
                confidence_report = self.confidence_engine.evaluate(
                    query=ir.raw_query,
                    answer=draft_answer,
                    risk_level=ir.risk_level,
                    sandbox_result=sandbox_res,
                    rag_chunks=rag_chunks if expected_rag or rag_chunks else None,
                    expected_rag=expected_rag,
                    budget_exhausted=True,
                )
                draft_answer = (
                    f"[ABSTAINED: Hard cost budget (${max_budget:.6f}) exhausted prior to "
                    f"heavy escalation] Evidence issues: {'; '.join(confidence_report.failure_evidence)}"
                )
            else:
                escalated = True
                active_pruning = pruning_res or self.tool_registry.prune_tools(ir.raw_query, top_k=3)
                static_ctx = (
                    self.rag_engine.get_static_domain_reference()
                    if include_static_context
                    else ""
                )
                evidence_block = "\n".join(f"- {e}" for e in confidence_report.failure_evidence)
                esc_prompt = (
                    f"{ir.raw_query}\n\n"
                    f"[Previous Draft Answer]: {draft_answer}\n"
                    f"[Verification Failure Evidence]:\n{evidence_block}"
                )
                if sandbox_res is not None and sandbox_res.success:
                    esc_prompt += (
                        f"\n[Verified Python Sandbox Result]: "
                        f"{sandbox_res.expression} = {sandbox_res.result}"
                    )
                if rag_chunks:
                    chunk_lines = "\n".join(
                        f"- ({c.chunk_id}) {c.title}: {c.content}" for c in rag_chunks
                    )
                    esc_prompt += f"\n[Retrieved Policy Evidence]:\n{chunk_lines}"

                esc_res: ProviderCallResult = await asyncio.to_thread(
                    self.provider_adapter.call_model,
                    model_name=esc_model,
                    system_instruction=(
                        "You are AdamPI Verification Escalation Tier. Fix the verification "
                        "failures strictly using the provided evidence."
                    ),
                    all_tool_schemas=active_pruning.all_tools,
                    pruned_tool_schemas=active_pruning.pruned_tools,
                    static_context=static_ctx,
                    user_query=esc_prompt,
                    thinking_effort="high",
                    simulate=simulate,
                )
                llm_results.append(esc_res)
                if esc_res.text.startswith("[SIMULATED:"):
                    draft_answer = _synthesize_simulated_text(
                        query=ir.raw_query,
                        model_name=esc_res.telemetry.model_used,
                        sandbox_result=sandbox_res,
                        rag_chunks=rag_chunks,
                    )
                else:
                    draft_answer = esc_res.text

                traces.append(
                    NodeExecutionTrace(
                        node_id="heavy_escalation",
                        node_type=NodeType.HEAVY_LLM,
                        status="ESCALATED",
                        latency_ms=esc_res.telemetry.latency_ms,
                        detail=(
                            f"Escalated to {esc_res.telemetry.model_used} "
                            f"({esc_res.telemetry.thinking_param_sent}) due to: "
                            f"{'; '.join(confidence_report.failure_evidence)}"
                        ),
                        metadata={
                            "model_used": esc_res.telemetry.model_used,
                            "thinking_param_sent": esc_res.telemetry.thinking_param_sent,
                            "actual_cost_usd": esc_res.telemetry.actual_cost_usd,
                        },
                    )
                )

                t_ver = time.perf_counter()
                confidence_report = self.confidence_engine.evaluate(
                    query=ir.raw_query,
                    answer=draft_answer,
                    risk_level=ir.risk_level,
                    sandbox_result=sandbox_res,
                    rag_chunks=rag_chunks if expected_rag or rag_chunks else None,
                    expected_rag=expected_rag,
                )
                traces.append(
                    NodeExecutionTrace(
                        node_id="verifier_escalation",
                        node_type=NodeType.VERIFIER,
                        status="COMPLETED" if confidence_report.verdict == Verdict.PASS else "FAILED",
                        latency_ms=round((time.perf_counter() - t_ver) * 1000.0, 3),
                        detail=(
                            f"Post-escalation Verdict={confidence_report.verdict.value} "
                            f"(score={confidence_report.overall_score:.2f})"
                        ),
                        metadata=confidence_report.model_dump(),
                    )
                )

        # Aggregate measured LLM telemetry across calls
        aggregated_telemetry = self._aggregate_telemetry(llm_results)

        # Write newly verified single-turn PASS answers back to SemanticCache
        if (
            confidence_report.verdict == Verdict.PASS
            and draft_answer.strip()
            and not conversation_history
        ):
            self.semantic_cache.store(
                query=ir.raw_query,
                answer=draft_answer,
                tenant_id=tenant_id,
            )

        simulated_provider_ms = sum(
            r.telemetry.latency_ms for r in llm_results if r.telemetry.is_simulated
        )
        total_ms = round(
            ((time.perf_counter() - started) * 1000.0) + simulated_provider_ms, 3
        )
        models_used = [r.telemetry.model_used for r in llm_results]
        replay = self._build_counterfactual_replay(
            ir=ir,
            telemetry=aggregated_telemetry,
            models_used=models_used,
            escalated=escalated,
            cache_hit=False,
            total_latency_ms=total_ms,
        )

        ver_passed = confidence_report.verdict == Verdict.PASS
        if confidence_report.verdict == Verdict.ABSTAIN:
            m_status = "ABSTAINED"
        elif aggregated_telemetry.is_simulated:
            m_status = "SIMULATED"
        else:
            m_status = "VERIFIED"

        vq_metrics = VerifiedQualityMetrics(
            estimated_cost_usd=(
                active_budget.estimated_total_cost_usd
                if active_budget
                else aggregated_telemetry.actual_cost_usd
            ),
            actual_cost_usd=aggregated_telemetry.actual_cost_usd,
            compression_savings_usd=(
                compression_report.estimated_cost_saved_usd if compression_report else 0.0
            ),
            model_calls_count=len(llm_results),
            tool_calls_count=tool_calls_count,
            verification_passed=ver_passed,
            escalated=escalated,
            cost_per_verified_answer_usd=(
                aggregated_telemetry.actual_cost_usd if ver_passed else None
            ),
            measurement_status=m_status,
        )

        return RuntimeExecutionResult(
            ir=ir,
            node_traces=traces,
            final_answer=draft_answer,
            telemetry=aggregated_telemetry,
            confidence=confidence_report,
            counterfactual_replay=replay,
            cache_lookup=cache_lookup_res,
            escalated=escalated,
            total_latency_ms=total_ms,
            budget_allocation=active_budget,
            compression_report=compression_report,
            verified_quality_metrics=vq_metrics,
        )

    def _aggregate_telemetry(self, llm_results: list[ProviderCallResult]) -> TelemetryReceipt:
        assert llm_results, "At least one LLM call must exist when not cache short-circuited"
        last = llm_results[-1].telemetry
        if len(llm_results) == 1:
            return last

        prompt_tokens = sum(r.telemetry.prompt_tokens for r in llm_results)
        cached_tokens = sum(r.telemetry.cached_tokens for r in llm_results)
        uncached_input = sum(r.telemetry.uncached_input_tokens for r in llm_results)
        visible_out = sum(r.telemetry.visible_output_tokens for r in llm_results)
        thinking_tok = sum(r.telemetry.thinking_tokens for r in llm_results)
        actual_cost = round(sum(r.telemetry.actual_cost_usd for r in llm_results), 10)
        latency_ms = round(sum(r.telemetry.latency_ms for r in llm_results), 2)

        return TelemetryReceipt(
            model_used=" -> ".join(r.telemetry.model_used for r in llm_results),
            thinking_param_sent=last.thinking_param_sent,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            uncached_input_tokens=uncached_input,
            visible_output_tokens=visible_out,
            thinking_tokens=thinking_tok,
            actual_cost_usd=actual_cost,
            latency_ms=latency_ms,
            cache_prediction=last.cache_prediction,
            prediction_matched_telemetry=all(
                r.telemetry.prediction_matched_telemetry for r in llm_results
            ),
            is_simulated=any(r.telemetry.is_simulated for r in llm_results),
        )

    def _build_counterfactual_replay(
        self,
        ir: ExecutionIR,
        telemetry: TelemetryReceipt,
        models_used: list[str],
        escalated: bool,
        cache_hit: bool,
        total_latency_ms: float,
    ) -> CounterfactualReplay:
        actual = ActualExecutionSummary(
            label="MEASURED",
            plan_id=ir.selected_plan.plan_id,
            models_used=models_used,
            escalated=escalated,
            cache_hit=cache_hit,
            actual_cost_usd=telemetry.actual_cost_usd,
            latency_ms=total_latency_ms,
            prompt_tokens=telemetry.prompt_tokens,
            cached_tokens=telemetry.cached_tokens,
            visible_output_tokens=telemetry.visible_output_tokens,
            thinking_tokens=telemetry.thinking_tokens,
        )

        alternatives: list[CounterfactualAlternative] = []
        heavy_cost_est = ir.selected_plan.estimated_cost_usd
        for cf in ir.counterfactual_plans:
            if cf.plan_id == "heavy_verified":
                heavy_cost_est = cf.estimated_cost_usd
            explanation = cf.rejection_reason or "Rejected by compiler utility optimization."
            if escalated and cf.plan_id == "heavy_verified":
                explanation = (
                    "Initially rejected by compiler under cost/latency preferences, "
                    "then invoked dynamically on escalation after verification failed."
                )
            alternatives.append(
                CounterfactualAlternative(
                    label="ESTIMATED",
                    plan_id=cf.plan_id,
                    name=cf.name,
                    estimated_cost_usd=cf.estimated_cost_usd,
                    estimated_latency_ms=cf.estimated_latency_ms,
                    estimated_quality=cf.estimated_quality,
                    feasible=cf.feasible,
                    compiler_explanation=explanation,
                )
            )

        # Ensure Naive Fixed Heavy Baseline is always present for savings comparison
        if ir.selected_plan.plan_id == "heavy_verified":
            heavy_profile = get_model_profile(self.heavy_model)
            heavy_cost_est = max(
                ir.selected_plan.estimated_cost_usd,
                calculate_exact_cost_usd(
                    heavy_profile.model_name,
                    prompt_tokens=1500,
                    cached_tokens=0,
                    visible_output_tokens=260,
                    thinking_tokens=450,
                ),
            )
            alternatives.append(
                CounterfactualAlternative(
                    label="ESTIMATED",
                    plan_id="naive_uncached_heavy",
                    name="Naive Uncached Fixed Heavy Baseline",
                    estimated_cost_usd=heavy_cost_est,
                    estimated_latency_ms=heavy_profile.base_latency_ms + 300.0,
                    estimated_quality=0.95,
                    feasible=True,
                    compiler_explanation="Reference baseline without prefix-cache optimization or semantic cache.",
                )
            )

        savings_usd = round(max(0.0, heavy_cost_est - telemetry.actual_cost_usd), 10)
        savings_pct = (
            round((savings_usd / heavy_cost_est) * 100.0, 2)
            if heavy_cost_est > 0
            else 0.0
        )

        return CounterfactualReplay(
            actual_execution=actual,
            alternatives=alternatives,
            estimated_savings_vs_heavy_usd=savings_usd,
            estimated_savings_vs_heavy_pct=savings_pct,
        )
