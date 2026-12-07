"""FastAPI Inference Control Plane for NeuroRoute."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.core.benchmark_runner import (
    DEFAULT_BENCHMARK_OUT,
    DEFAULT_VQIBC_BENCHMARK_OUT,
    BenchmarkReport,
    BenchmarkRunner,
    VQIBCComparativeReport,
    run_vqibc_comparative_benchmark,
)
from backend.core.budget_controller import ResourceBudget, VerifiedQualityMetrics
from backend.core.compiler import compile_execution_ir
from backend.core.confidence import ConfidenceReport, Verdict
from backend.core.context_compressor import CompressionReport, ConversationTurn
from backend.core.dag_runtime import (
    CounterfactualReplay,
    DAGRuntime,
    NodeExecutionTrace,
)
from backend.core.embedder import SharedEmbedder
from backend.core.ir_schema import ExecutionIR, RequestConstraints, TelemetryReceipt
from backend.core.live_probe import DEFAULT_PROBE_OUT, LiveProbeReport, run_live_probe
from backend.core.policy_store import (
    ExecutionRecord,
    PolicyStateSummary,
    SafeLinUCB,
    WalletTokenSummary,
)
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import GeminiProviderAdapter, estimate_tokens
from backend.core.rag_engine import LocalRAGEngine, ToolSchemaRegistry
from backend.core.security_guard import SecurityScanResult, scan_and_sanitize
from backend.core.semantic_cache import CacheLookupResult, EntityVerifiedSemanticCache

load_dotenv()


class ExecuteRequest(BaseModel):
    """Input payload for POST /api/execute."""

    query: str = Field(..., min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    alpha_cost_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    beta_latency_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    gamma_risk_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    max_cost_usd: Optional[float] = Field(default=None, gt=0.0)
    max_latency_ms: Optional[int] = Field(default=None, gt=0)
    force_model: Optional[str] = None
    include_static_context: bool = False
    simulate: Optional[bool] = None
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    enable_context_compression: bool = True
    enable_budget_controller: bool = True
    use_rag: bool = True
    block_on_injection: bool = True


class ExecuteResponse(BaseModel):
    """Complete compiled + executed + verified + counterfactual payload."""

    ir: ExecutionIR
    node_traces: list[NodeExecutionTrace]
    final_answer: str
    telemetry: TelemetryReceipt
    confidence: ConfidenceReport
    counterfactual_replay: CounterfactualReplay
    cache_lookup: Optional[CacheLookupResult] = None
    escalated: bool
    total_latency_ms: float
    policy_update: dict[str, Any]
    budget_allocation: Optional[ResourceBudget] = None
    compression_report: Optional[CompressionReport] = None
    verified_quality_metrics: Optional[VerifiedQualityMetrics] = None
    security_scan: Optional[SecurityScanResult] = None
    audit_hash: str = ""


class RawExecuteRequest(BaseModel):
    """Input payload for POST /api/execute/raw (Raw Baseline without NeuroRoute)."""

    query: str = Field(..., min_length=1)
    model_name: str = "gemini-3.5-flash"
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    include_full_tools: bool = True
    simulate: Optional[bool] = None
    block_on_injection: bool = True


class RawExecuteResponse(BaseModel):
    """Telemetry and answer payload for unoptimized direct API execution."""

    request_id: str
    final_answer: str
    model_used: str
    prompt_tokens: int
    visible_output_tokens: int
    thinking_tokens: int
    total_tokens: int
    actual_cost_usd: float
    latency_ms: float
    is_simulated: bool
    provider_label: str
    security_scan: SecurityScanResult
    audit_hash: str


class TokensSummaryResponse(BaseModel):
    """Live API Token Wallet balance and prompt cost ledger."""

    wallet: WalletTokenSummary
    recent_records: list[ExecutionRecord]


class KBUploadRequest(BaseModel):
    """Add a custom knowledge document into the local FAISS RAG store."""

    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10, max_length=12000)
    category: str = Field(default="custom", max_length=60)
    entities: list[str] = Field(default_factory=list)


class TelemetryRecentResponse(BaseModel):
    """Recent execution records paired with cumulative savings."""

    records: list[ExecutionRecord]
    cumulative_actual_cost_usd: float
    cumulative_baseline_cost_usd: float
    cumulative_savings_usd: float
    total_executions: int


class BenchmarkRunRequest(BaseModel):
    """Input payload for POST /api/benchmark/run."""

    alpha_cost_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    include_ablations: bool = True
    simulate: bool = True


class LiveProbeRequest(BaseModel):
    """Input payload for POST /api/benchmark/live-probe."""

    model_name: str = "gemini-2.5-flash"
    simulate: bool = False


class ControlPlaneState:
    """Container for runtime singletons initialized in FastAPI lifespan."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        cache_path: Optional[Path | str] = None,
        benchmark_out_path: Optional[Path | str] = None,
        probe_out_path: Optional[Path | str] = None,
    ) -> None:
        self.embedder = SharedEmbedder.get_instance()
        self.semantic_cache = EntityVerifiedSemanticCache(
            embedder=self.embedder,
            persist_path=cache_path,
            similarity_threshold=0.80,
        )
        self.rag_engine = LocalRAGEngine(embedder=self.embedder)
        self.tool_registry = ToolSchemaRegistry(embedder=self.embedder)
        self.provider_adapter = GeminiProviderAdapter()
        self.runtime = DAGRuntime(
            semantic_cache=self.semantic_cache,
            rag_engine=self.rag_engine,
            tool_registry=self.tool_registry,
            provider_adapter=self.provider_adapter,
        )
        self.policy_store = SafeLinUCB(db_path=db_path)
        self.benchmark_out_path = (
            Path(benchmark_out_path) if benchmark_out_path else DEFAULT_BENCHMARK_OUT
        )
        self.probe_out_path = (
            Path(probe_out_path) if probe_out_path else DEFAULT_PROBE_OUT
        )
        self.benchmark_runner = BenchmarkRunner(
            output_path=self.benchmark_out_path,
            embedder=self.embedder,
        )


def create_app(
    db_path: Optional[Path | str] = None,
    cache_path: Optional[Path | str] = None,
    benchmark_out_path: Optional[Path | str] = None,
    probe_out_path: Optional[Path | str] = None,
) -> FastAPI:
    """Create and configure the NeuroRoute FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resolved_db = db_path or os.getenv("NEUROROUTE_DB_PATH")
        resolved_cache = cache_path or os.getenv("NEUROROUTE_CACHE_PATH")
        application.state.control_plane = ControlPlaneState(
            db_path=resolved_db,
            cache_path=resolved_cache,
            benchmark_out_path=benchmark_out_path,
            probe_out_path=probe_out_path,
        )
        yield

    application = FastAPI(
        title="NeuroRoute Inference Compiler & Adaptive Runtime",
        version="0.4.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api"):
            response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    def _cp() -> ControlPlaneState:
        if not hasattr(application.state, "control_plane"):
            application.state.control_plane = ControlPlaneState(
                db_path=db_path,
                cache_path=cache_path,
                benchmark_out_path=benchmark_out_path,
                probe_out_path=probe_out_path,
            )
        return application.state.control_plane

    @application.get("/", response_model=None)
    def root_status(request: Request) -> Any:
        accept = request.headers.get("accept", "")
        if "text/html" in accept:
            return HTMLResponse(
                content=(
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<title>AdamPI API Backend</title></head>"
                    "<body style='font-family:-apple-system,BlinkMacSystemFont,sans-serif;"
                    "background:#ffffff;color:#1d1d1f;display:flex;align-items:center;"
                    "justify-content:center;min-height:100vh;margin:0;'>"
                    "<div style='border:1px solid #d2d2d7;background:#f5f5f7;border-radius:20px;"
                    "padding:28px 34px;max-width:460px;text-align:center;'>"
                    "<div style='display:inline-flex;align-items:center;gap:8px;font-size:12px;"
                    "font-weight:600;color:#15803d;background:#f0fdf4;border:1px solid #bbf7d0;"
                    "padding:4px 12px;border-radius:999px;'>● Running</div>"
                    "<h1 style='margin:14px 0 6px;font-size:24px;letter-spacing:-0.02em;'>"
                    "AdamPI Inference Backend</h1>"
                    "<p style='margin:0 0 18px;font-size:14px;color:#6e6e73;line-height:1.5;'>"
                    "FastAPI control plane is active and serving your live Vercel frontend.</p>"
                    "<a href='/api/health' style='display:inline-block;background:#0071e3;"
                    "color:#fff;text-decoration:none;padding:9px 18px;border-radius:999px;"
                    "font-size:13px;font-weight:500;'>Inspect /api/health</a>"
                    "</div></body></html>"
                )
            )
        return JSONResponse(
            {
                "status": "ok",
                "service": "AdamPI Adaptive Inference Control Plane",
                "health": "/api/health",
            }
        )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        cp = _cp()
        has_live_key, provider_label = cp.provider_adapter.has_live_provider()
        offline_fallback = (
            os.getenv("NEUROROUTE_OFFLINE_FALLBACK", "false").lower() == "true"
        )
        provider_mode = f"live_{provider_label}" if has_live_key else "offline_fallback"
        return {
            "status": "ok",
            "provider_mode": provider_mode,
            "provider_label": provider_label,
            "has_live_provider": has_live_key,
            "offline_fallback_enabled": offline_fallback,
            "kb_chunks_loaded": len(cp.rag_engine.documents),
            "semantic_cache_size": cp.semantic_cache.size(),
            "registered_tools": len(cp.tool_registry.tools),
            "token_wallet_limit": int(os.getenv("NEUROROUTE_TOKEN_WALLET_LIMIT", "100000")),
        }

    @application.post("/api/execute", response_model=ExecuteResponse)
    async def execute_request(req: ExecuteRequest) -> ExecuteResponse:
        cp = _cp()
        sec = scan_and_sanitize(
            req.query,
            block_on_injection=req.block_on_injection,
        )
        if sec.blocked:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "blocked_by_security_guard",
                    "reason": sec.block_reason,
                    "flags": sec.injection_flags,
                },
            )

        sanitized_history = [
            ConversationTurn(
                role=turn.role,
                content=scan_and_sanitize(turn.content, block_on_injection=False).sanitized_text,
            )
            for turn in req.conversation_history
        ]

        constraints = RequestConstraints(
            alpha_cost_weight=req.alpha_cost_weight,
            beta_latency_weight=req.beta_latency_weight,
            gamma_risk_weight=req.gamma_risk_weight,
            max_cost_usd=req.max_cost_usd,
            max_latency_ms=req.max_latency_ms,
        )

        try:
            ir = compile_execution_ir(raw_query=sec.sanitized_text, constraints=constraints)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        selected_ir, bandit_meta = cp.policy_store.select_plan(ir)

        if req.simulate is not None:
            use_simulate = req.simulate
        else:
            has_live_key, _ = cp.provider_adapter.has_live_provider()
            use_simulate = not has_live_key

        hist_stats = cp.policy_store.get_task_performance_stats(
            selected_ir.task_type.value,
            selected_ir.risk_level.value,
        )

        try:
            exec_res = await cp.runtime.execute(
                ir=selected_ir,
                tenant_id=req.tenant_id,
                force_model=req.force_model,
                include_static_context=req.include_static_context,
                simulate=use_simulate,
                conversation_history=sanitized_history,
                enable_context_compression=req.enable_context_compression,
                enable_budget_controller=req.enable_budget_controller,
                historical_stats=hist_stats,
                use_rag=req.use_rag,
            )
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM provider error: {exc}",
            ) from exc

        baseline_cost = exec_res.telemetry.actual_cost_usd + (
            exec_res.counterfactual_replay.estimated_savings_vs_heavy_usd
        )
        vqm = exec_res.verified_quality_metrics
        comp = exec_res.compression_report
        bud = exec_res.budget_allocation

        policy_update = cp.policy_store.record_and_update(
            ir=selected_ir,
            actual_cost_usd=exec_res.telemetry.actual_cost_usd,
            baseline_cost_usd=round(baseline_cost, 10),
            latency_ms=exec_res.total_latency_ms,
            confidence_score=exec_res.confidence.overall_score,
            verification_passed=(exec_res.confidence.verdict == Verdict.PASS),
            escalated=exec_res.escalated,
            cache_hit=bool(exec_res.cache_lookup and exec_res.cache_lookup.hit),
            slot_blocked=bool(
                exec_res.cache_lookup and exec_res.cache_lookup.blocked_by_slot_verifier
            ),
            prompt_tokens=exec_res.telemetry.prompt_tokens,
            cached_tokens=exec_res.telemetry.cached_tokens,
            thinking_tokens=exec_res.telemetry.thinking_tokens,
            visible_output_tokens=exec_res.telemetry.visible_output_tokens,
            original_input_tokens=comp.original_tokens if comp else exec_res.telemetry.prompt_tokens,
            compressed_input_tokens=comp.compressed_tokens if comp else exec_res.telemetry.prompt_tokens,
            compression_savings_usd=comp.estimated_cost_saved_usd if comp else 0.0,
            max_output_tokens_allocated=bud.max_output_tokens if bud else 1024,
            model_calls_count=vqm.model_calls_count if vqm else 0,
            tool_calls_count=vqm.tool_calls_count if vqm else 0,
            estimated_cost_usd=vqm.estimated_cost_usd if vqm else exec_res.telemetry.actual_cost_usd,
            abstained=(exec_res.confidence.verdict == Verdict.ABSTAIN),
            security_redactions=sec.redactions_count,
        )
        policy_update["bandit_selection"] = bandit_meta

        return ExecuteResponse(
            ir=exec_res.ir,
            node_traces=exec_res.node_traces,
            final_answer=exec_res.final_answer,
            telemetry=exec_res.telemetry,
            confidence=exec_res.confidence,
            counterfactual_replay=exec_res.counterfactual_replay,
            cache_lookup=exec_res.cache_lookup,
            escalated=exec_res.escalated,
            total_latency_ms=exec_res.total_latency_ms,
            policy_update=policy_update,
            budget_allocation=exec_res.budget_allocation,
            compression_report=exec_res.compression_report,
            verified_quality_metrics=exec_res.verified_quality_metrics,
            security_scan=sec,
            audit_hash=str(policy_update.get("audit_hash", "")),
        )

    @application.post("/api/execute/raw", response_model=RawExecuteResponse)
    async def execute_raw_baseline(req: RawExecuteRequest) -> RawExecuteResponse:
        """Direct unoptimized LLM call (no cache, no RAG, no AST sandbox, no VQ-IBC, no tool pruning)."""
        cp = _cp()
        sec = scan_and_sanitize(
            req.query,
            block_on_injection=req.block_on_injection,
        )
        if sec.blocked:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "blocked_by_security_guard",
                    "reason": sec.block_reason,
                    "flags": sec.injection_flags,
                },
            )

        has_live_key, provider_label = cp.provider_adapter.has_live_provider()
        use_simulate = (not has_live_key) if req.simulate is None else req.simulate

        raw_sys = (
            "You are a helpful general AI assistant. "
            "Answer the user accurately and thoroughly using any provided conversation context and tool declarations."
        )
        history_block = "\n".join(
            f"{turn.role}: {scan_and_sanitize(turn.content, block_on_injection=False).sanitized_text}"
            for turn in req.conversation_history
        )
        full_user_prompt = (
            f"[Conversation History]\n{history_block}\n\n[User Request]\n{sec.sanitized_text}"
            if history_block
            else sec.sanitized_text
        )
        raw_tools = list(cp.tool_registry.tools) if req.include_full_tools else []
        request_id = f"raw-{uuid.uuid4().hex[:10]}"

        t0 = time.perf_counter()
        try:
            call_res = await asyncio.to_thread(
                cp.provider_adapter.call_model,
                model_name=req.model_name,
                system_instruction=raw_sys,
                all_tool_schemas=raw_tools,
                pruned_tool_schemas=raw_tools,
                static_context="",
                user_query=full_user_prompt,
                thinking_effort="high",
                max_output_tokens=1024,
                temperature=0.3,
                simulate=use_simulate,
            )
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM provider error: {exc}",
            ) from exc
        latency_ms = round(max(call_res.telemetry.latency_ms, (time.perf_counter() - t0) * 1000.0), 2)

        tel = call_res.telemetry
        audit_hash = cp.policy_store.record_raw_baseline_execution(
            request_id=request_id,
            query=sec.sanitized_text,
            model_used=tel.model_used,
            prompt_tokens=tel.prompt_tokens,
            visible_output_tokens=tel.visible_output_tokens,
            thinking_tokens=tel.thinking_tokens,
            actual_cost_usd=tel.actual_cost_usd,
            latency_ms=latency_ms,
            security_redactions=sec.redactions_count,
        )

        return RawExecuteResponse(
            request_id=request_id,
            final_answer=call_res.text,
            model_used=tel.model_used,
            prompt_tokens=tel.prompt_tokens,
            visible_output_tokens=tel.visible_output_tokens,
            thinking_tokens=tel.thinking_tokens,
            total_tokens=tel.prompt_tokens + tel.visible_output_tokens + tel.thinking_tokens,
            actual_cost_usd=tel.actual_cost_usd,
            latency_ms=latency_ms,
            is_simulated=tel.is_simulated,
            provider_label="offline_simulation" if tel.is_simulated else provider_label,
            security_scan=sec,
            audit_hash=audit_hash,
        )

    @application.get("/api/tokens/summary", response_model=TokensSummaryResponse)
    def get_tokens_summary(
        limit: int = Query(default=50, ge=1, le=200),
        wallet_limit_tokens: Optional[int] = Query(default=None, ge=1000),
    ) -> TokensSummaryResponse:
        cp = _cp()
        resolved_limit = wallet_limit_tokens or int(
            os.getenv("NEUROROUTE_TOKEN_WALLET_LIMIT", "100000")
        )
        wallet = cp.policy_store.get_wallet_token_summary(wallet_limit_tokens=resolved_limit)
        records = cp.policy_store.get_recent_executions(limit=limit)
        return TokensSummaryResponse(wallet=wallet, recent_records=records)

    @application.get("/api/kb/info")
    def get_kb_info() -> dict[str, Any]:
        cp = _cp()
        docs = cp.rag_engine.documents
        return {
            "total_docs": len(docs),
            "sample_domain": "Enterprise FinTech & Cloud Ops (Reference Pack)",
            "titles": [
                {"id": d.get("id"), "title": d.get("title"), "category": d.get("category")}
                for d in docs
            ],
        }

    @application.post("/api/kb/upload")
    def upload_kb_doc(req: KBUploadRequest) -> dict[str, Any]:
        cp = _cp()
        sec = scan_and_sanitize(req.content, block_on_injection=True)
        if sec.blocked:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "blocked_by_security_guard",
                    "reason": sec.block_reason,
                    "flags": sec.injection_flags,
                },
            )
        doc = cp.rag_engine.add_document(
            title=req.title,
            content=sec.sanitized_text,
            category=req.category,
            entities=req.entities,
        )
        return {
            "status": "indexed",
            "document": doc,
            "total_docs": len(cp.rag_engine.documents),
            "security_redactions": sec.redactions_count,
        }

    @application.get("/api/telemetry/recent", response_model=TelemetryRecentResponse)
    def recent_telemetry(limit: int = Query(default=25, ge=1, le=200)) -> TelemetryRecentResponse:
        cp = _cp()
        records = cp.policy_store.get_recent_executions(limit=limit)
        summary = cp.policy_store.get_policy_state()
        return TelemetryRecentResponse(
            records=records,
            cumulative_actual_cost_usd=summary.cumulative_actual_cost_usd,
            cumulative_baseline_cost_usd=summary.cumulative_baseline_cost_usd,
            cumulative_savings_usd=summary.cumulative_savings_usd,
            total_executions=summary.total_executions,
        )

    @application.get("/api/policy/state", response_model=PolicyStateSummary)
    def policy_state() -> PolicyStateSummary:
        return _cp().policy_store.get_policy_state()

    @application.post("/api/policy/reset")
    def reset_policy_and_cache() -> dict[str, Any]:
        cp = _cp()
        cp.policy_store.reset()
        cp.semantic_cache.clear()
        return {
            "status": "reset",
            "semantic_cache_size": cp.semantic_cache.size(),
            "total_executions": 0,
        }

    @application.post("/api/benchmark/run", response_model=BenchmarkReport)
    async def run_benchmark(req: BenchmarkRunRequest) -> BenchmarkReport:
        cp = _cp()
        return await cp.benchmark_runner.run(
            alpha_cost_weight=req.alpha_cost_weight,
            include_ablations=req.include_ablations,
            simulate=req.simulate,
            save_to_disk=True,
        )

    @application.get("/api/benchmark/latest", response_model=BenchmarkReport)
    def get_latest_benchmark() -> BenchmarkReport:
        cp = _cp()
        if not cp.benchmark_out_path.exists():
            raise HTTPException(
                status_code=404,
                detail="No benchmark report found yet. Run POST /api/benchmark/run first.",
            )
        raw = json.loads(cp.benchmark_out_path.read_text(encoding="utf-8"))
        return BenchmarkReport.model_validate(raw)

    @application.post("/api/benchmark/live-probe", response_model=LiveProbeReport)
    def trigger_live_probe(req: LiveProbeRequest) -> LiveProbeReport:
        cp = _cp()
        try:
            return run_live_probe(
                model_name=req.model_name,
                simulate=req.simulate,
                output_path=cp.probe_out_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/benchmark/vqibc", response_model=VQIBCComparativeReport)
    async def run_vqibc_benchmark(req: BenchmarkRunRequest) -> VQIBCComparativeReport:
        cp = _cp()
        return await run_vqibc_comparative_benchmark(
            alpha_cost_weight=req.alpha_cost_weight,
            simulate=req.simulate,
            save_to_disk=True,
            embedder=cp.embedder,
        )

    @application.get("/api/benchmark/vqibc/latest", response_model=VQIBCComparativeReport)
    def get_latest_vqibc_benchmark() -> VQIBCComparativeReport:
        if not DEFAULT_VQIBC_BENCHMARK_OUT.exists():
            raise HTTPException(
                status_code=404,
                detail="No VQ-IBC comparative benchmark found yet. Run POST /api/benchmark/vqibc first.",
            )
        raw = json.loads(DEFAULT_VQIBC_BENCHMARK_OUT.read_text(encoding="utf-8"))
        return VQIBCComparativeReport.model_validate(raw)

    return application


app = create_app()
