"""Stage 1 automated verification suite: IR, Pricing, Cache-Floor Paradox, Thinking Adapter, and Compiler."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.core.compiler import analyze_request, compile_execution_ir
from backend.core.ir_schema import (
    NodeType,
    RequestConstraints,
    RiskLevel,
    TaskType,
)
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import (
    GeminiProviderAdapter,
    build_thinking_config,
    serialize_canonical_request,
    solve_cache_boundary,
)


class TestThinkingPolicyAdapter:
    """Verify generation-aware thinking configs with zero cross-generation leaks."""

    @pytest.mark.parametrize("model", ["gemini-2.5-flash-lite", "gemini-2.5-flash"])
    def test_gemini_2_5_emits_integer_budget_only(self, model: str) -> None:
        low_cfg = build_thinking_config(model, "low")
        med_cfg = build_thinking_config(model, "medium")
        high_cfg = build_thinking_config(model, "high")

        assert low_cfg == {"thinking_budget": 0}
        assert med_cfg == {"thinking_budget": 512}
        assert high_cfg == {"thinking_budget": 2048}
        for cfg in (low_cfg, med_cfg, high_cfg):
            assert "thinking_level" not in cfg
            assert isinstance(cfg["thinking_budget"], int)

    @pytest.mark.parametrize(
        "model",
        ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-4-neon", "gemini-4-hydrogen"],
    )
    def test_gemini_3_and_4_emit_level_enum_only(self, model: str) -> None:
        low_cfg = build_thinking_config(model, "low")
        med_cfg = build_thinking_config(model, "medium")
        high_cfg = build_thinking_config(model, "high")

        assert low_cfg == {"thinking_level": "LOW"}
        assert med_cfg == {"thinking_level": "MEDIUM"}
        assert high_cfg == {"thinking_level": "HIGH"}
        for cfg in (low_cfg, med_cfg, high_cfg):
            assert "thinking_budget" not in cfg

    def test_gemini_4_supports_xhigh_while_3x_caps_at_high(self) -> None:
        assert build_thinking_config("gemini-4-neon", "xhigh") == {"thinking_level": "XHIGH"}
        assert build_thinking_config("gemini-3.8-flash", "xhigh") == {"thinking_level": "HIGH"}


class TestCacheBoundaryParadoxSolver:
    """Verify all 3 branches of the Pruning vs. Cache-Floor Paradox."""

    def test_paradox_branch_retains_tools_to_preserve_cache_discount(self) -> None:
        # 1800 + 2500 = 4300 (>= 4096 floor); pruning to 1400 drops to 3200 (< 4096 floor)
        pred = solve_cache_boundary(
            model_name="gemini-4-neon",
            base_static_tokens=1800,
            all_tools_tokens=2500,
            pruned_tools_tokens=1400,
            dynamic_tokens=200,
        )
        assert pred.model_cache_floor_tokens == 4096
        assert pred.pruning_applied is False
        assert pred.predicted_cache_hit is True
        assert pred.estimated_static_prefix_tokens == 4300
        assert pred.projected_cached_tokens == 4300
        # 4300 * 0.15/1M + 200 * 3.00/1M = 0.000645 + 0.0006 = 0.001245
        assert pred.projected_input_cost_usd == pytest.approx(0.001245, rel=1e-6)
        assert pred.projected_input_cost_usd < pred.naive_input_cost_usd
        assert "Paradox resolved" in pred.pruning_decision_reason

    def test_sub_floor_branch_prunes_tools_and_predicts_miss(self) -> None:
        # Even full tools (1200 + 1800 = 3000) < 4096 floor on gemini-4-neon
        pred = solve_cache_boundary(
            model_name="gemini-4-neon",
            base_static_tokens=1200,
            all_tools_tokens=1800,
            pruned_tools_tokens=600,
            dynamic_tokens=150,
        )
        assert pred.pruning_applied is True
        assert pred.predicted_cache_hit is False
        assert pred.estimated_static_prefix_tokens == 1800
        assert pred.projected_cached_tokens == 0
        # (1800 + 150) * 3.00/1M = 0.00585
        assert pred.projected_input_cost_usd == pytest.approx(0.00585, rel=1e-6)
        assert "below model cache floor" in pred.pruning_decision_reason

    def test_post_pruning_above_floor_prunes_and_preserves_cache(self) -> None:
        # Gemini 2.5 floor = 2048. Pruned prefix = 1800 + 600 = 2400 >= 2048
        pred = solve_cache_boundary(
            model_name="gemini-2.5-flash",
            base_static_tokens=1800,
            all_tools_tokens=1500,
            pruned_tools_tokens=600,
            dynamic_tokens=100,
        )
        assert pred.model_cache_floor_tokens == 2048
        assert pred.pruning_applied is True
        assert pred.predicted_cache_hit is True
        assert pred.estimated_static_prefix_tokens == 2400
        assert pred.projected_cached_tokens == 2400
        assert pred.projected_input_cost_usd < pred.naive_input_cost_usd


class TestCanonicalSerializer:
    """Ensure deterministic byte-identical static prefix across distinct queries."""

    def test_byte_identical_prefix_invariance(self) -> None:
        tools_order_a = [
            {"name": "zebra_tool", "description": "Z", "parameters": {"b": 2, "a": 1}},
            {"name": "alpha_tool", "description": "A", "parameters": {"y": 2, "x": 1}},
        ]
        tools_order_b = [
            {"parameters": {"x": 1, "y": 2}, "description": "A", "name": "alpha_tool"},
            {"parameters": {"a": 1, "b": 2}, "description": "Z", "name": "zebra_tool"},
        ]

        req1 = serialize_canonical_request(
            system_instruction="You are NeuroRoute.",
            tool_schemas=tools_order_a,
            static_context="Company policy v4.",
            user_query="What is the refund window for annual plans?",
        )
        req2 = serialize_canonical_request(
            system_instruction="You are NeuroRoute.",
            tool_schemas=tools_order_b,
            static_context="Company policy v4.",
            user_query="Calculate 15% of 4200.",
        )

        assert req1.static_prefix == req2.static_prefix
        assert req1.static_prefix_sha256 == req2.static_prefix_sha256
        assert req1.full_contents.endswith("What is the refund window for annual plans?")
        assert req2.full_contents.endswith("Calculate 15% of 4200.")


class TestExactBillingMath:
    """Verify strict separation of uncached, cached, visible output, and thinking tokens."""

    def test_neon_exact_cost_breakdown(self) -> None:
        # gemini-4-neon: $3.00/1M in, 95% cache discount ($0.15/1M cached), $15.00/1M out
        cost = calculate_exact_cost_usd(
            model_name="gemini-4-neon",
            prompt_tokens=6000,
            cached_tokens=5000,
            visible_output_tokens=200,
            thinking_tokens=800,
        )
        # uncached input: 1000 * 3.00 / 1e6 = 0.003
        # cached input:   5000 * 0.15 / 1e6 = 0.00075
        # output+think:   1000 * 15.00 / 1e6 = 0.015
        # total = 0.01875
        assert cost == pytest.approx(0.01875, rel=1e-8)

    def test_thinking_tokens_increase_cost_even_with_zero_visible_output(self) -> None:
        profile = get_model_profile("gemini-2.5-flash")
        assert profile.output_cost_per_1m == 2.50
        cost = calculate_exact_cost_usd(
            model_name="gemini-2.5-flash",
            prompt_tokens=1000,
            cached_tokens=0,
            visible_output_tokens=0,
            thinking_tokens=1000,
        )
        # 1000 * 0.30/1e6 + 1000 * 2.50/1e6 = 0.0003 + 0.0025 = 0.0028
        assert cost == pytest.approx(0.0028, rel=1e-8)


class TestProviderTelemetryExtraction:
    """Verify simulation honesty and live usage_metadata extraction."""

    def test_simulated_call_marks_is_simulated_true(self) -> None:
        adapter = GeminiProviderAdapter(api_key=None)
        res = adapter.call_model(
            model_name="gemini-2.5-flash-lite",
            system_instruction="Be concise.",
            all_tool_schemas=[],
            pruned_tool_schemas=[],
            static_context="",
            user_query="Explain what an API is.",
            thinking_effort="low",
            simulate=True,
        )
        assert res.telemetry.is_simulated is True
        assert res.telemetry.thinking_param_sent == {"thinking_budget": 0}
        assert res.telemetry.cache_prediction.predicted_cache_hit is False
        assert res.telemetry.prediction_matched_telemetry is True

    def test_live_sdk_usage_metadata_parsed_with_is_simulated_false(self) -> None:
        fake_response = SimpleNamespace(
            text="Cached response",
            usage_metadata=SimpleNamespace(
                prompt_token_count=4500,
                cached_content_token_count=4200,
                candidates_token_count=120,
                thoughts_token_count=300,
            ),
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = fake_response

        large_ctx = "policy clause " * 1400  # > 4096 estimated tokens
        with patch("backend.core.provider_adapter.genai.Client", return_value=mock_client):
            adapter = GeminiProviderAdapter(api_key="test-key")
            res = adapter.call_model(
                model_name="gemini-4-neon",
                system_instruction="Follow policy strictly.",
                all_tool_schemas=[],
                pruned_tool_schemas=[],
                static_context=large_ctx,
                user_query="Summarize refund SLA.",
                thinking_effort="medium",
                simulate=False,
            )

        assert res.telemetry.is_simulated is False
        assert res.telemetry.thinking_param_sent == {"thinking_level": "MEDIUM"}
        assert res.telemetry.prompt_tokens == 4500
        assert res.telemetry.cached_tokens == 4200
        assert res.telemetry.uncached_input_tokens == 300
        assert res.telemetry.visible_output_tokens == 120
        assert res.telemetry.thinking_tokens == 300
        assert res.telemetry.cache_prediction.predicted_cache_hit is True
        assert res.telemetry.prediction_matched_telemetry is True
        expected_cost = calculate_exact_cost_usd("gemini-4-neon", 4500, 4200, 120, 300)
        assert res.telemetry.actual_cost_usd == pytest.approx(expected_cost, rel=1e-8)


class TestMultiObjectiveIRCompiler:
    """Verify query classification, alpha sensitivity, and hard budget rejection."""

    def test_task_classification_routes_appropriately(self) -> None:
        assert analyze_request("What is an API?")[0] == TaskType.SIMPLE_QA
        assert analyze_request("What does our refund policy document say?")[0] == TaskType.DOC_QA
        assert analyze_request("Calculate the percentage growth of 1250 over 1000.")[0] == TaskType.MATH_DATA
        t_risk, risk, _ = analyze_request(
            "Provide legal compliance and tax audit guidance for SEC filing."
        )
        assert t_risk == TaskType.HIGH_RISK_ADVICE
        assert risk == RiskLevel.HIGH

    def test_alpha_shift_changes_selected_plan_from_accuracy_to_frugal(self) -> None:
        query = (
            "Compare two multi-region investment compliance strategies and analyze "
            "contractual liability tradeoffs."
        )
        max_acc_ir = compile_execution_ir(
            query,
            RequestConstraints(
                alpha_cost_weight=0.1,
                beta_latency_weight=0.2,
                gamma_risk_weight=0.3,
            ),
        )
        frugal_ir = compile_execution_ir(
            query,
            RequestConstraints(
                alpha_cost_weight=0.9,
                beta_latency_weight=0.2,
                gamma_risk_weight=0.3,
            ),
        )

        assert max_acc_ir.selected_plan.plan_id == "heavy_verified"
        assert frugal_ir.selected_plan.plan_id != "heavy_verified"
        assert (
            frugal_ir.selected_plan.estimated_cost_usd
            < max_acc_ir.selected_plan.estimated_cost_usd
        )
        assert len(frugal_ir.counterfactual_plans) == 3
        assert all(p.rejection_reason for p in frugal_ir.counterfactual_plans)

    def test_math_query_compiles_to_python_sandbox_dag(self) -> None:
        ir = compile_execution_ir("Calculate the percentage margin of 450 revenue and 300 cost.")
        assert ir.task_type == TaskType.MATH_DATA
        assert ir.selected_plan.plan_id == "tool_assisted"
        node_types = [n.node_type for n in ir.selected_plan.nodes]
        assert NodeType.PYTHON_SANDBOX in node_types
        assert NodeType.VERIFIER in node_types

    def test_strict_max_cost_rejects_heavy_plan_as_infeasible(self) -> None:
        ir = compile_execution_ir(
            "Analyze legal compliance liability and compare regulatory options.",
            RequestConstraints(
                alpha_cost_weight=0.05,
                beta_latency_weight=0.1,
                gamma_risk_weight=0.2,
                max_cost_usd=0.002,
            ),
        )
        assert ir.selected_plan.plan_id != "heavy_verified"
        heavy_cf = next(
            p for p in ir.counterfactual_plans if p.plan_id == "heavy_verified"
        )
        assert heavy_cf.feasible is False
        assert heavy_cf.rejection_reason is not None
        assert "max_cost_usd" in heavy_cf.rejection_reason

    def test_impossible_budget_raises_error(self) -> None:
        with pytest.raises(ValueError, match="No feasible execution plan"):
            compile_execution_ir(
                "Explain what an API is.",
                RequestConstraints(max_cost_usd=1e-7),
            )
