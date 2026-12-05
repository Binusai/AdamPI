"""Stage 2 automated verification suite: Semantic Cache, AST Sandbox, Local RAG, and Tool Pruning."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.embedder import SharedEmbedder
from backend.core.python_sandbox import evaluate, extract_math_expression
from backend.core.rag_engine import LocalRAGEngine, ToolSchemaRegistry
from backend.core.semantic_cache import EntityVerifiedSemanticCache


@pytest.fixture(scope="module")
def embedder() -> SharedEmbedder:
    return SharedEmbedder.get_instance()


@pytest.fixture(scope="module")
def rag_engine(embedder: SharedEmbedder) -> LocalRAGEngine:
    return LocalRAGEngine(embedder=embedder)


@pytest.fixture(scope="module")
def tool_registry(embedder: SharedEmbedder) -> ToolSchemaRegistry:
    return ToolSchemaRegistry(embedder=embedder)


class TestEntityVerifiedSemanticCache:
    """Verify true paraphrase hits, tenant isolation, and adversarial false-hit blocking."""

    def test_true_hit_paraphrase_and_persistence(
        self, embedder: SharedEmbedder, tmp_path: Path
    ) -> None:
        cache_file = tmp_path / "semantic_cache.json"
        cache = EntityVerifiedSemanticCache(
            embedder=embedder, persist_path=cache_file, similarity_threshold=0.88
        )
        expected_answer = "Mumbai UPI instant settlement is capped at INR 100,000 per transaction."
        cache.store(
            query="What is the UPI transaction limit in Mumbai?",
            answer=expected_answer,
            tenant_id="tenant_alpha",
        )

        hit_res = cache.lookup(
            query="What is the Mumbai UPI transaction limit?",
            tenant_id="tenant_alpha",
        )
        assert hit_res.hit is True
        assert hit_res.blocked_by_slot_verifier is False
        assert hit_res.answer == expected_answer
        assert hit_res.similarity_score >= 0.88
        assert hit_res.latency_ms < 500.0

        # Tenant isolation: tenant_beta must not receive tenant_alpha's cached data
        cross_tenant = cache.lookup(
            query="What is the Mumbai UPI transaction limit?",
            tenant_id="tenant_beta",
        )
        assert cross_tenant.hit is False

        # Reload from JSON persistence
        reloaded = EntityVerifiedSemanticCache(
            embedder=embedder, persist_path=cache_file, similarity_threshold=0.88
        )
        assert reloaded.size() == 1
        assert reloaded.lookup("What is the Mumbai UPI transaction limit?", "tenant_alpha").hit is True

    def test_blocks_entity_swap_mumbai_vs_delhi(self, embedder: SharedEmbedder) -> None:
        cache = EntityVerifiedSemanticCache(embedder=embedder, similarity_threshold=0.82)
        cache.store(
            query="What is the refund limit in Mumbai?",
            answer="Mumbai limits info.",
        )
        res = cache.lookup("What is the refund limit in Delhi?")
        assert res.hit is False
        assert res.blocked_by_slot_verifier is True
        assert res.mismatch_reason is not None
        assert "Entity mismatch" in res.mismatch_reason

    def test_blocks_number_swap_99_5_vs_98_0(self, embedder: SharedEmbedder) -> None:
        cache = EntityVerifiedSemanticCache(embedder=embedder, similarity_threshold=0.82)
        cache.store(
            query="Calculate SLA credit for 99.5% uptime",
            answer="15% service credit.",
        )
        res = cache.lookup("Calculate SLA credit for 98.0% uptime")
        assert res.hit is False
        assert res.blocked_by_slot_verifier is True
        assert res.mismatch_reason is not None
        assert "Number mismatch" in res.mismatch_reason

    def test_blocks_negation_flip(self, embedder: SharedEmbedder) -> None:
        cache = EntityVerifiedSemanticCache(embedder=embedder, similarity_threshold=0.85)
        cache.store(
            query="Does Enterprise plan include PCI compliance?",
            answer="Yes, Enterprise includes certified PCI-DSS v4.0 Level-1 compliance.",
        )
        res = cache.lookup("Does Enterprise plan not include PCI compliance?")
        assert res.hit is False
        assert res.blocked_by_slot_verifier is True
        assert res.mismatch_reason is not None
        assert "Negation mismatch" in res.mismatch_reason

    def test_blocks_period_swap_q1_vs_q3(self, embedder: SharedEmbedder) -> None:
        cache = EntityVerifiedSemanticCache(embedder=embedder, similarity_threshold=0.82)
        cache.store(
            query="Show Q1 2026 revenue",
            answer="Q1 2026 revenue was $14.20M.",
        )
        res = cache.lookup("Show Q3 2026 revenue")
        assert res.hit is False
        assert res.blocked_by_slot_verifier is True
        assert res.mismatch_reason is not None
        assert "Period mismatch" in res.mismatch_reason


class TestPythonASTSandbox:
    """Verify deterministic financial accuracy and strict security against code injection."""

    def test_financial_formulas_and_expression_extraction(self) -> None:
        pct = evaluate("pct_change(1000, 1250)")
        assert pct.success is True
        assert pct.result == pytest.approx(25.0, rel=1e-6)

        comp = evaluate("compound_interest(10000, 0.08, 5)")
        assert comp.success is True
        assert comp.result == pytest.approx(14693.280768, rel=1e-6)

        stats = evaluate("round(mean([14.20, 16.80, 19.45]), 2)")
        assert stats.success is True
        assert stats.result == pytest.approx(16.82, rel=1e-6)

        extracted = extract_math_expression("Calculate 15% of 4200")
        assert extracted is not None
        extracted_res = evaluate(extracted)
        assert extracted_res.success is True
        assert extracted_res.result == pytest.approx(630.0, rel=1e-6)

    @pytest.mark.parametrize(
        "malicious_expr",
        [
            "__import__('os').system('echo pwned')",
            "open('/etc/passwd')",
            "(1).__class__.__base__",
            "9**9**9",
            "[x for x in range(10)]",
            "lambda x: x + 1",
        ],
    )
    def test_blocks_injection_and_dos_attempts(self, malicious_expr: str) -> None:
        res = evaluate(malicious_expr)
        assert res.success is False
        assert res.result is None
        assert res.error is not None


class TestRAGAndToolPruningIntegration:
    """Verify local FAISS retrieval, >65% schema pruning, and Paradox Solver wiring."""

    def test_rag_retrieves_exact_target_documents(self, rag_engine: LocalRAGEngine) -> None:
        sla_res = rag_engine.retrieve("What is the Enterprise Cloud SLA penalty below 98.0% uptime?", top_k=3)
        assert len(sla_res.chunks) >= 1
        assert sla_res.chunks[0].chunk_id == "doc_sla_enterprise"

        mumbai_res = rag_engine.retrieve("What is the Mumbai UPI retail settlement cap?", top_k=3)
        assert len(mumbai_res.chunks) >= 1
        assert mumbai_res.chunks[0].chunk_id == "doc_reg_mumbai"

        q3_res = rag_engine.retrieve("What was Q3 2026 consolidated revenue and ARR?", top_k=3)
        assert len(q3_res.chunks) >= 1
        assert q3_res.chunks[0].chunk_id == "doc_fin_q3_2026"

        static_ref = rag_engine.get_static_domain_reference()
        assert len(static_ref.split()) >= 1800

    def test_tool_pruning_exceeds_65_percent_and_integrates_with_cache_paradox(
        self,
        rag_engine: LocalRAGEngine,
        tool_registry: ToolSchemaRegistry,
    ) -> None:
        query = "Check Enterprise SLA uptime credit for 98.5% availability in Mumbai"
        pruning = tool_registry.prune_tools(query=query, top_k=3)

        assert len(pruning.all_tools) == 12
        assert len(pruning.pruned_tools) == 3
        assert pruning.token_reduction_pct > 65.0
        assert "check_sla_credit" in pruning.selected_tool_names

        # Outcome 1 (Sub-floor): small static context -> below 4096 floor -> prune tools
        pred_subfloor, _ = tool_registry.plan_cache_with_pruning(
            model_name="gemini-4-neon",
            query=query,
            system_instruction="You are NeuroRoute FinTech Ops.",
            static_context="",
            top_k=3,
        )
        assert pred_subfloor.pruning_applied is True
        assert pred_subfloor.predicted_cache_hit is False

        # Outcome 2 (Paradox Zone): ~3400-token reference + all_tools (>= 4096),
        # while ~3400-token reference + pruned_tools (< 4096) -> retains full tools to preserve 95% cache
        static_ref = rag_engine.get_static_domain_reference()
        paradox_ctx = static_ref[:13600]
        pred_paradox, _ = tool_registry.plan_cache_with_pruning(
            model_name="gemini-4-neon",
            query=query,
            system_instruction="You are NeuroRoute FinTech Ops.",
            static_context=paradox_ctx,
            top_k=3,
        )
        assert pred_paradox.model_cache_floor_tokens == 4096
        assert pred_paradox.pruning_applied is False
        assert pred_paradox.predicted_cache_hit is True
        assert pred_paradox.projected_input_cost_usd < pred_paradox.naive_input_cost_usd
        assert "Paradox resolved" in pred_paradox.pruning_decision_reason

        # Outcome 3 (Post-pruning still above floor): full static_domain_reference (~3950 tokens) + pruned_tools >= 4096
        pred_both, _ = tool_registry.plan_cache_with_pruning(
            model_name="gemini-4-neon",
            query=query,
            system_instruction="You are NeuroRoute FinTech Ops.",
            static_context=static_ref,
            top_k=3,
        )
        assert pred_both.pruning_applied is True
        assert pred_both.predicted_cache_hit is True
        assert pred_both.projected_cached_tokens >= 4096
