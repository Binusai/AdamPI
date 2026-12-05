"""VQ-IBC (Verified-Quality Adaptive Inference Budget Controller) & Context Compression test suite."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.core.benchmark_runner import run_vqibc_comparative_benchmark
from backend.core.budget_controller import AdaptiveBudgetController, TaskPerformanceStats
from backend.core.compiler import compile_execution_ir
from backend.core.confidence import Verdict
from backend.core.context_compressor import ContextCompressionEngine, _slots_preserved
from backend.core.dag_runtime import DAGRuntime
from backend.core.embedder import SharedEmbedder
from backend.core.ir_schema import RequestConstraints
from backend.core.policy_store import SafeLinUCB
from backend.core.provider_adapter import GeminiProviderAdapter, serialize_canonical_request
from backend.core.rag_engine import LocalRAGEngine, ToolSchemaRegistry
from backend.core.semantic_cache import EntityVerifiedSemanticCache
from backend.main import create_app


@pytest.fixture(scope="module")
def embedder() -> SharedEmbedder:
    return SharedEmbedder.get_instance()


class TestAdaptiveBudgetAllocation:
    """Tests 1-4, 8, 10: Complexity, Frugal/Max-Accuracy, Budget Caps, High-Risk Lock."""

    def test_simple_vs_complex_resource_budgets(self) -> None:
        ctrl = AdaptiveBudgetController()
        simple_ir = compile_execution_ir("What is an API?")
        complex_ir = compile_execution_ir(
            "Analyze chargeback compliance thresholds and evaluate legal regulatory tradeoffs across regions."
        )

        simple_b = ctrl.allocate(simple_ir)
        complex_b = ctrl.allocate(complex_ir)

        assert simple_b.max_output_tokens <= 256
        assert simple_b.thinking_effort == "low"
        assert simple_b.thinking_param == {"thinking_budget": 0}
        assert simple_b.rag_top_k == 0

        assert complex_b.input_context_budget_tokens > simple_b.input_context_budget_tokens
        assert complex_b.max_output_tokens >= 896
        assert complex_b.rag_top_k >= 3
        assert complex_b.verification_required is True
        assert complex_b.escalation_reserve_usd > 0.0

    def test_frugal_vs_max_accuracy_allocation(self) -> None:
        ctrl = AdaptiveBudgetController()
        query = "Compare Enterprise and Sovereign SLA rules for multi-region uptime."
        frugal_ir = compile_execution_ir(
            query, RequestConstraints(alpha_cost_weight=0.9)
        )
        acc_ir = compile_execution_ir(
            query, RequestConstraints(alpha_cost_weight=0.1)
        )

        frugal_b = ctrl.allocate(frugal_ir)
        acc_b = ctrl.allocate(acc_ir)

        assert frugal_b.input_context_budget_tokens < acc_b.input_context_budget_tokens
        assert frugal_b.max_output_tokens < acc_b.max_output_tokens
        assert frugal_b.estimated_total_cost_usd <= acc_b.estimated_total_cost_usd

    def test_generation_safe_thinking_on_gemini_4(self) -> None:
        ctrl = AdaptiveBudgetController()
        simple_ir = compile_execution_ir("What is JSON?")
        b = ctrl.allocate(simple_ir, force_model="gemini-4-neon")
        # Gemini 4 does not support integer thinking_budget=0; must emit thinking_level=LOW
        assert b.thinking_param == {"thinking_level": "LOW"}
        assert "thinking_budget" not in b.thinking_param

    def test_high_risk_cannot_bypass_mandatory_verification_even_at_max_frugality(self) -> None:
        ctrl = AdaptiveBudgetController()
        hr_ir = compile_execution_ir(
            "Evaluate RBI legal compliance and tax audit liability for cross-border payouts.",
            RequestConstraints(alpha_cost_weight=1.0),
        )
        b = ctrl.allocate(hr_ir)
        assert b.verification_required is True
        assert b.rag_top_k >= 3
        assert b.min_confidence_threshold >= 0.75

    def test_strict_budget_cap_disarms_escalation(self) -> None:
        ctrl = AdaptiveBudgetController()
        ir = compile_execution_ir(
            "What is an API?", RequestConstraints(max_cost_usd=0.0001)
        )
        b = ctrl.allocate(ir)
        assert b.allow_escalation is False
        assert b.escalation_reserve_usd == 0.0

    def test_historical_failure_feedback_increases_budget(self) -> None:
        ctrl = AdaptiveBudgetController()
        ir = compile_execution_ir("What is the Mumbai transaction limit?")
        base_b = ctrl.allocate(ir)
        degraded_stats = TaskPerformanceStats(
            task_type=ir.task_type.value,
            risk_level=ir.risk_level.value,
            total_runs=6,
            verified_runs=3,
            verified_pass_rate=0.50,
            escalation_rate=0.50,
        )
        upgraded_b = ctrl.allocate(ir, historical_stats=degraded_stats)
        assert upgraded_b.historical_adjustment_applied is True
        assert upgraded_b.rag_top_k > base_b.rag_top_k
        assert upgraded_b.thinking_effort != "low"


class TestContextCompressionEngine:
    """Tests 5-6: Preservation of numbers/dates/negations/entities & static prefix invariance."""

    def test_preserves_critical_slots_and_removes_duplicates_and_noise(
        self, embedder: SharedEmbedder
    ) -> None:
        engine = ContextCompressionEngine(embedder=embedder)
        history = [
            {"role": "user", "content": "Hi there! Hope your week is going great."},
            {"role": "assistant", "content": "Hello! Please let me know if you need anything else."},
            {"role": "user", "content": "By the way, did we order office lunch for Friday?"},
            {
                "role": "user",
                "content": "Important constraint: in Q3 2026 for Mumbai, do NOT waive PCI-DSS rules and keep cap at 100000.",
            },
            {
                "role": "user",
                "content": "Important constraint: in Q3 2026 for Mumbai, do NOT waive PCI-DSS rules and keep cap at 100000.",
            },
            {"role": "assistant", "content": "Understood, Q3 2026 Mumbai rule noted."},
            {"role": "user", "content": "Just to clarify, check our Enterprise SLA terms."},
        ]

        rep = engine.compress_dynamic_context(
            query="What is the transaction limit in Mumbai for Q3 2026?",
            conversation_history=history,
            target_budget_tokens=60,
            recent_turns_to_keep=2,
        )

        assert rep.original_tokens > rep.compressed_tokens
        assert rep.compression_pct > 0.0
        assert rep.preserved_critical_info is True
        assert rep.fallback_triggered is False
        # Critical numbers, periods, entities, and negations must remain intact
        text_lower = rep.compressed_context_text.lower()
        assert "100000" in text_lower
        assert "q3" in text_lower and "2026" in text_lower
        assert "mumbai" in text_lower
        assert "pci-dss" in text_lower
        assert "not" in text_lower

    def test_preservation_gate_detects_missing_slots_and_static_prefix_invariant(
        self, embedder: SharedEmbedder
    ) -> None:
        ok, missing = _slots_preserved(
            "Mumbai Q3 2026 limit is 100000 and must NOT exceed.",
            "Limit is 50000.",
        )
        assert ok is False
        assert len(missing) >= 3

        # System instruction and sorted tools remain byte-identical regardless of dynamic tail compression
        tools = [{"name": "check_sla_credit", "description": "SLA"}]
        s1 = serialize_canonical_request("System rule v1.", tools, "Static KB", "Query A")
        s2 = serialize_canonical_request("System rule v1.", tools, "Static KB", "[Conversation Context]: compressed\n\nQuery B")
        assert s1.static_prefix_sha256 == s2.static_prefix_sha256


class TestSafetyMissingTelemetryAndLinUCB:
    """Tests 7, 9, 11: Missing usage_metadata resilience, escalation, and verified-only LinUCB."""

    def test_missing_usage_metadata_does_not_crash(self) -> None:
        fake_response = SimpleNamespace(text="Clean answer.", usage_metadata=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = fake_response

        with patch("backend.core.provider_adapter.genai.Client", return_value=mock_client):
            adapter = GeminiProviderAdapter(api_key="test-key")
            res = adapter.call_model(
                model_name="gemini-2.5-flash-lite",
                system_instruction="Be concise.",
                all_tool_schemas=[],
                pruned_tool_schemas=[],
                static_context="",
                user_query="What is an API?",
                simulate=False,
            )
        assert res.telemetry.prompt_tokens == 0
        assert res.telemetry.actual_cost_usd == 0.0
        assert res.telemetry.is_simulated is False

    def test_safelinucb_never_positively_learns_from_abstained_or_unverified(
        self, tmp_path: Path
    ) -> None:
        store = SafeLinUCB(db_path=tmp_path / "vqibc_policy.db")
        ir = compile_execution_ir("What is an API?")

        # Abstained outcome must not update LinUCB arm pull count
        abstain_out = store.record_and_update(
            ir=ir,
            actual_cost_usd=0.0001,
            baseline_cost_usd=0.015,
            latency_ms=320.0,
            confidence_score=0.30,
            verification_passed=False,
            escalated=False,
            cache_hit=False,
            slot_blocked=False,
            prompt_tokens=150,
            cached_tokens=0,
            thinking_tokens=0,
            visible_output_tokens=20,
            abstained=True,
        )
        assert abstain_out["arm_updated"] is None
        assert abstain_out["bandit_learned_verified_only"] is False
        assert abstain_out["cost_per_verified_answer_usd"] is None
        assert store.arms[ir.selected_plan.plan_id]["pull_count"] == 0

        # Failed verification produces <= 0 reward, never positive reward
        fail_out = store.record_and_update(
            ir=ir,
            actual_cost_usd=0.0002,
            baseline_cost_usd=0.015,
            latency_ms=350.0,
            confidence_score=0.45,
            verification_passed=False,
            escalated=False,
            cache_hit=False,
            slot_blocked=False,
            prompt_tokens=200,
            cached_tokens=0,
            thinking_tokens=0,
            visible_output_tokens=50,
            abstained=False,
        )
        assert fail_out["reward"] <= 0.0
        assert fail_out["bandit_learned_verified_only"] is False

        # Verified pass computes cost_per_verified_answer_usd and positive reward
        pass_out = store.record_and_update(
            ir=ir,
            actual_cost_usd=0.00012,
            baseline_cost_usd=0.015,
            latency_ms=330.0,
            confidence_score=0.95,
            verification_passed=True,
            escalated=False,
            cache_hit=False,
            slot_blocked=False,
            prompt_tokens=200,
            cached_tokens=0,
            thinking_tokens=0,
            visible_output_tokens=60,
            abstained=False,
        )
        assert pass_out["bandit_learned_verified_only"] is True
        assert pass_out["cost_per_verified_answer_usd"] == pytest.approx(0.00012)
        stats = store.get_task_performance_stats(ir.task_type.value, ir.risk_level.value)
        assert stats.total_runs == 3
        assert stats.verified_runs == 1


class TestVQIBCEndToEndAndComparativeBenchmark:
    """Tests 9, 12: FastAPI VQ-IBC integration & 4-way comparative benchmark."""

    def test_fastapi_execute_returns_vqibc_and_compression_reports(
        self, tmp_path: Path
    ) -> None:
        app = create_app(
            db_path=tmp_path / "app.db",
            cache_path=tmp_path / "cache.json",
            benchmark_out_path=tmp_path / "bench.json",
            probe_out_path=tmp_path / "probe.json",
        )
        with TestClient(app) as client:
            res = client.post(
                "/api/execute",
                json={
                    "query": "What is the transaction limit in Mumbai?",
                    "alpha_cost_weight": 0.5,
                    "simulate": True,
                    "conversation_history": [
                        {"role": "user", "content": "Hi there!"},
                        {"role": "assistant", "content": "Hello!"},
                        {
                            "role": "user",
                            "content": "Reminder: Q3 2026 Mumbai audit must NOT waive PCI-DSS.",
                        },
                        {
                            "role": "user",
                            "content": "Reminder: Q3 2026 Mumbai audit must NOT waive PCI-DSS.",
                        },
                        {"role": "user", "content": "Did we order office coffee?"},
                    ],
                },
            )
            assert res.status_code == 200
            data = res.json()
            assert data["budget_allocation"] is not None
            assert data["compression_report"] is not None
            assert data["verified_quality_metrics"] is not None
            assert data["compression_report"]["compression_pct"] > 0.0
            assert data["compression_report"]["preserved_critical_info"] is True
            assert data["verified_quality_metrics"]["verification_passed"] is True
            assert data["verified_quality_metrics"]["cost_per_verified_answer_usd"] > 0.0

    @pytest.mark.asyncio
    async def test_comparative_vqibc_benchmark(
        self, tmp_path: Path, embedder: SharedEmbedder
    ) -> None:
        out_path = tmp_path / "vqibc_comp.json"
        rep = await run_vqibc_comparative_benchmark(
            alpha_cost_weight=0.5,
            simulate=True,
            save_to_disk=True,
            output_path=out_path,
            embedder=embedder,
        )
        assert out_path.exists()
        assert len(rep.results) == 4
        by_name = {r.system_name: r for r in rep.results}
        existing = by_name["Existing NeuroRoute"]
        upgraded = by_name["Complete Upgraded NeuroRoute (VQ-IBC + Compression)"]

        assert upgraded.input_tokens < existing.input_tokens
        assert upgraded.thinking_tokens < existing.thinking_tokens
        assert upgraded.cost_per_verified_answer_usd < existing.cost_per_verified_answer_usd
        assert upgraded.accuracy_pct >= existing.accuracy_pct
        assert upgraded.compression_savings_pct > 0.0
