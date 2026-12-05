"""Stage 3 integration & adversarial test suite: Confidence, DAGRuntime, Escalation, LinUCB, FastAPI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.core.compiler import compile_execution_ir
from backend.core.confidence import ConfidenceEngine, Verdict
from backend.core.dag_runtime import DAGRuntime
from backend.core.embedder import SharedEmbedder
from backend.core.ir_schema import (
    CachePrediction,
    CandidatePlan,
    DAGNode,
    ExecutionIR,
    NodeType,
    RequestConstraints,
    RiskLevel,
    TaskType,
    TelemetryReceipt,
)
from backend.core.provider_adapter import (
    GeminiProviderAdapter,
    ProviderCallResult,
    SerializedRequest,
)
from backend.core.rag_engine import LocalRAGEngine, ToolSchemaRegistry
from backend.core.semantic_cache import EntityVerifiedSemanticCache
from backend.main import create_app


@pytest.fixture(scope="module")
def shared_embedder() -> SharedEmbedder:
    return SharedEmbedder.get_instance()


@pytest.fixture(scope="module")
def rag_engine(shared_embedder: SharedEmbedder) -> LocalRAGEngine:
    return LocalRAGEngine(embedder=shared_embedder)


@pytest.fixture(scope="module")
def tool_registry(shared_embedder: SharedEmbedder) -> ToolSchemaRegistry:
    return ToolSchemaRegistry(embedder=shared_embedder)


def _make_runtime(
    embedder: SharedEmbedder,
    rag_engine: LocalRAGEngine,
    tool_registry: ToolSchemaRegistry,
    cache_threshold: float = 0.88,
    adapter: GeminiProviderAdapter | None = None,
) -> DAGRuntime:
    cache = EntityVerifiedSemanticCache(
        embedder=embedder, similarity_threshold=cache_threshold
    )
    return DAGRuntime(
        semantic_cache=cache,
        rag_engine=rag_engine,
        tool_registry=tool_registry,
        provider_adapter=adapter or GeminiProviderAdapter(api_key=None),
        confidence_engine=ConfidenceEngine(),
    )


def _fake_call_result(
    model_name: str,
    text: str,
    cost_usd: float = 0.00008,
    thinking_param: dict | None = None,
) -> ProviderCallResult:
    pred = CachePrediction(
        model_name=model_name,
        estimated_static_prefix_tokens=150,
        model_cache_floor_tokens=2048,
        pruning_applied=True,
        pruning_decision_reason="Test mock",
        predicted_cache_hit=False,
        projected_cached_tokens=0,
        projected_input_cost_usd=cost_usd,
        naive_input_cost_usd=cost_usd,
    )
    receipt = TelemetryReceipt(
        model_used=model_name,
        thinking_param_sent=thinking_param or {"thinking_budget": 0},
        prompt_tokens=200,
        cached_tokens=0,
        uncached_input_tokens=200,
        visible_output_tokens=40,
        thinking_tokens=0,
        actual_cost_usd=cost_usd,
        latency_ms=25.0,
        cache_prediction=pred,
        prediction_matched_telemetry=True,
        is_simulated=True,
    )
    ser = SerializedRequest(
        system_instruction="sys",
        static_prefix="prefix",
        dynamic_tail="tail",
        full_contents="prefix\n\ntail",
        static_prefix_sha256="0" * 64,
    )
    return ProviderCallResult(text=text, telemetry=receipt, serialized_request=ser)


class TestDAGRuntimeAndVerification:
    """Verify cache short-circuiting, slot-verifier fallthrough, sandbox verification, and escalation."""

    @pytest.mark.asyncio
    async def test_cache_short_circuit_skips_downstream_llm_nodes(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        runtime = _make_runtime(shared_embedder, rag_engine, tool_registry)
        query = "What is the Enterprise Cloud SLA uptime guarantee?"
        ir = compile_execution_ir(query)

        first = await runtime.execute(ir, simulate=True)
        assert first.confidence.verdict == Verdict.PASS
        assert first.telemetry.actual_cost_usd > 0.0
        assert runtime.semantic_cache.size() == 1

        second = await runtime.execute(ir, simulate=True)
        assert second.cache_lookup is not None
        assert second.cache_lookup.hit is True
        assert second.telemetry.actual_cost_usd == 0.0
        assert second.telemetry.model_used == "semantic-micro-cache"
        skipped_llm = [
            t
            for t in second.node_traces
            if t.node_type in (NodeType.FAST_LLM, NodeType.HEAVY_LLM, NodeType.RAG_RETRIEVE)
        ]
        assert len(skipped_llm) >= 1
        assert all(t.status == "SKIPPED" for t in skipped_llm)

    @pytest.mark.asyncio
    async def test_adversarial_slot_verifier_fallthrough_executes_rag_and_llm(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        runtime = _make_runtime(
            shared_embedder, rag_engine, tool_registry, cache_threshold=0.80
        )
        q_mumbai = "What is the transaction limit in Mumbai?"
        q_delhi = "What is the transaction limit in Delhi?"

        res_mumbai = await runtime.execute(compile_execution_ir(q_mumbai), simulate=True)
        assert res_mumbai.confidence.verdict == Verdict.PASS

        res_delhi = await runtime.execute(compile_execution_ir(q_delhi), simulate=True)
        assert res_delhi.cache_lookup is not None
        assert res_delhi.cache_lookup.hit is False
        assert res_delhi.cache_lookup.blocked_by_slot_verifier is True
        assert "Entity mismatch" in (res_delhi.cache_lookup.mismatch_reason or "")
        assert res_delhi.telemetry.actual_cost_usd > 0.0
        assert "Delhi" in res_delhi.final_answer or "delhi" in res_delhi.final_answer.lower()

    @pytest.mark.asyncio
    async def test_parallel_dag_and_python_sandbox_verification_pass(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        runtime = _make_runtime(shared_embedder, rag_engine, tool_registry)
        ir = compile_execution_ir("Calculate 15% of 4200")
        res = await runtime.execute(ir, simulate=True)

        node_order = [t.node_type for t in res.node_traces]
        assert NodeType.PYTHON_SANDBOX in node_order
        assert NodeType.FAST_LLM in node_order
        assert NodeType.VERIFIER in node_order
        assert node_order.index(NodeType.PYTHON_SANDBOX) < node_order.index(NodeType.FAST_LLM)
        assert res.confidence.signals["python_numeric_check"] == 1.0
        assert res.confidence.verdict == Verdict.PASS
        assert "630" in res.final_answer

    @pytest.mark.asyncio
    async def test_parallel_wave_execution_runs_independent_nodes_concurrently(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        runtime = _make_runtime(shared_embedder, rag_engine, tool_registry)
        parallel_plan = CandidatePlan(
            plan_id="parallel_test",
            name="Parallel RAG + Sandbox",
            nodes=[
                DAGNode(id="n1", node_type=NodeType.CACHE_LOOKUP, depends_on=[], purpose="Cache"),
                DAGNode(id="n2", node_type=NodeType.RAG_RETRIEVE, depends_on=["n1"], purpose="RAG"),
                DAGNode(id="n3", node_type=NodeType.PYTHON_SANDBOX, depends_on=["n1"], purpose="Math"),
                DAGNode(
                    id="n4",
                    node_type=NodeType.FAST_LLM,
                    depends_on=["n2", "n3"],
                    model_tier="gemini-2.5-flash-lite",
                    thinking_setting="budget:0",
                    purpose="Synthesize",
                ),
                DAGNode(id="n5", node_type=NodeType.VERIFIER, depends_on=["n2", "n3", "n4"], purpose="Verify"),
            ],
            estimated_quality=0.95,
            estimated_cost_usd=0.0005,
            estimated_latency_ms=450.0,
            estimated_risk=0.05,
            utility_score=0.88,
            feasible=True,
        )
        ir = ExecutionIR(
            request_id="req_parallel",
            raw_query="Calculate 15% of 4200 under Enterprise SLA",
            task_type=TaskType.MATH_DATA,
            risk_level=RiskLevel.LOW,
            required_capabilities=["python_sandbox", "retrieval"],
            constraints=RequestConstraints(),
            selected_plan=parallel_plan,
            counterfactual_plans=[],
        )
        res = await runtime.execute(ir, simulate=True)
        assert res.confidence.verdict == Verdict.PASS
        assert {t.node_id for t in res.node_traces} == {"n1", "n2", "n3", "n4", "n5"}

    @pytest.mark.asyncio
    async def test_forced_automatic_escalation_on_numeric_mismatch(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        mock_adapter = MagicMock(spec=GeminiProviderAdapter)
        mock_adapter.call_model.side_effect = [
            _fake_call_result(
                "gemini-2.5-flash-lite",
                "The calculated result is 9999.0.",  # Wrong number! Sandbox gives 630.0
                cost_usd=0.00008,
                thinking_param={"thinking_budget": 0},
            ),
            _fake_call_result(
                "gemini-4-neon",
                "Corrected after verification: 15% of 4200 equals 630.0.",
                cost_usd=0.014,
                thinking_param={"thinking_level": "HIGH"},
            ),
        ]

        runtime = _make_runtime(
            shared_embedder, rag_engine, tool_registry, adapter=mock_adapter
        )
        ir = compile_execution_ir("Calculate 15% of 4200")
        res = await runtime.execute(ir, simulate=False)

        assert res.escalated is True
        assert mock_adapter.call_model.call_count == 2
        esc_traces = [t for t in res.node_traces if t.node_id == "heavy_escalation"]
        assert len(esc_traces) == 1
        assert esc_traces[0].status == "ESCALATED"
        assert "Numeric mismatch" in esc_traces[0].detail
        assert res.confidence.verdict == Verdict.PASS
        assert "630" in res.final_answer
        assert "gemini-4-neon" in res.telemetry.model_used

    @pytest.mark.asyncio
    async def test_hard_cost_budget_cap_blocks_escalation_and_abstains(
        self,
        shared_embedder: SharedEmbedder,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        mock_adapter = MagicMock(spec=GeminiProviderAdapter)
        mock_adapter.call_model.return_value = _fake_call_result(
            "gemini-2.5-flash-lite",
            "Err",  # Triggers structural failure -> ESCALATE
            cost_usd=0.00008,
        )

        runtime = _make_runtime(
            shared_embedder, rag_engine, tool_registry, adapter=mock_adapter
        )
        ir = compile_execution_ir(
            "Explain what an API is.",
            constraints=RequestConstraints(max_cost_usd=0.0001),
        )
        res = await runtime.execute(ir, simulate=False)

        # Must refuse to call HEAVY_LLM because 0.00008 + ~0.014 > 0.0001
        assert mock_adapter.call_model.call_count == 1
        assert res.escalated is False
        assert res.confidence.verdict == Verdict.ABSTAIN
        assert "ABSTAINED" in res.final_answer


class TestFastAPIPolicyAndSQLite:
    """Verify FastAPI control plane, SQLite persistence, Counterfactual Replay, and LinUCB."""

    def test_fastapi_execute_telemetry_and_linucb_updates(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_neuroroute.db"
        cache_file = tmp_path / "test_cache.json"
        app = create_app(db_path=db_file, cache_path=cache_file)

        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            h_data = health.json()
            assert h_data["status"] == "ok"
            assert h_data["kb_chunks_loaded"] >= 15

            r1 = client.post(
                "/api/execute",
                json={
                    "query": "Calculate 15% of 4200",
                    "alpha_cost_weight": 0.6,
                    "beta_latency_weight": 0.3,
                    "simulate": True,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["confidence"]["verdict"] == "PASS"
            assert d1["counterfactual_replay"]["actual_execution"]["label"] == "MEASURED"
            assert all(
                alt["label"] == "ESTIMATED"
                for alt in d1["counterfactual_replay"]["alternatives"]
            )
            assert d1["policy_update"]["pull_count"] == 1

            r2 = client.post(
                "/api/execute",
                json={
                    "query": "What is the Mumbai UPI settlement cap?",
                    "alpha_cost_weight": 0.5,
                    "beta_latency_weight": 0.3,
                    "include_static_context": True,
                    "simulate": True,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["telemetry"]["cache_prediction"]["predicted_cache_hit"] is True
            assert d2["telemetry"]["prediction_matched_telemetry"] is True

            recent = client.get("/api/telemetry/recent?limit=10")
            assert recent.status_code == 200
            rec_data = recent.json()
            assert rec_data["total_executions"] == 2
            assert len(rec_data["records"]) == 2
            assert rec_data["cumulative_savings_usd"] >= 0.0

            policy = client.get("/api/policy/state")
            assert policy.status_code == 200
            pol_data = policy.json()
            assert pol_data["total_executions"] == 2
            total_pulls = sum(a["pull_count"] for a in pol_data["arms"])
            assert total_pulls == 2

            reset_res = client.post("/api/policy/reset")
            assert reset_res.status_code == 200
            assert client.get("/api/policy/state").json()["total_executions"] == 0
