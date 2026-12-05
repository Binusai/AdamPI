"""Stage 4 verification suite: 50-query benchmark, ablations, live probe, and FastAPI endpoints."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.benchmark_runner import DEFAULT_QUERIES_PATH, BenchmarkRunner
from backend.core.embedder import SharedEmbedder
from backend.core.live_probe import run_live_probe
from backend.main import create_app


class TestBenchmarkDataset:
    """Verify 50-query dataset structure and bucket counts."""

    def test_dataset_has_50_queries_across_6_buckets(self) -> None:
        raw = json.loads(DEFAULT_QUERIES_PATH.read_text(encoding="utf-8"))
        queries = raw["queries"]
        assert len(queries) == 50

        counts = Counter(q["bucket"] for q in queries)
        assert counts == {
            "simple_qa": 10,
            "doc_rag": 10,
            "math_finance": 10,
            "high_risk_complex": 8,
            "cache_repeat_pairs": 6,
            "adversarial_slot_swaps": 6,
        }
        for item in queries:
            assert item["id"]
            assert item["query"]
            if item["bucket"] == "math_finance":
                assert item["expected_numeric"] is not None
            else:
                assert len(item["expected_keywords"]) >= 1


class TestBenchmarkAndAblationInvariants:
    """Verify full 50-query benchmark + 4 ablations satisfy all engineering claims."""

    @pytest.mark.asyncio
    async def test_50_query_benchmark_and_ablations_pass_invariants(
        self, tmp_path: Path
    ) -> None:
        out_file = tmp_path / "bench_report.json"
        runner = BenchmarkRunner(
            output_path=out_file,
            embedder=SharedEmbedder.get_instance(),
        )
        report = await runner.run(
            alpha_cost_weight=0.5,
            include_ablations=True,
            simulate=True,
            save_to_disk=True,
        )

        assert report.total_queries == 50
        assert report.elapsed_wall_seconds < 45.0
        assert out_file.exists()

        by_name = {r.name: r for r in report.results}
        assert set(by_name.keys()) == {
            "fixed_heavy",
            "fixed_cheap",
            "naive_router",
            "neuroroute_full",
            "ablation_no_semantic_cache",
            "ablation_no_slot_verifier",
            "ablation_no_cache_floor_solver",
            "ablation_no_thinking_control",
        }

        heavy = by_name["fixed_heavy"]
        cheap = by_name["fixed_cheap"]
        naive = by_name["naive_router"]
        nr = by_name["neuroroute_full"]
        no_cache = by_name["ablation_no_semantic_cache"]
        no_slot = by_name["ablation_no_slot_verifier"]
        no_floor = by_name["ablation_no_cache_floor_solver"]
        no_think = by_name["ablation_no_thinking_control"]

        # Cost & Accuracy invariants
        assert nr.total_cost_usd < heavy.total_cost_usd * 0.70  # >= 30% lower cost
        assert nr.cost_reduction_vs_heavy_pct >= 30.0
        assert nr.accuracy_pct >= heavy.accuracy_pct - 2.0
        assert nr.accuracy_pct > cheap.accuracy_pct
        assert nr.accuracy_pct > naive.accuracy_pct

        # Slot-verifier & semantic cache invariants
        assert nr.cache_hits >= 5
        assert no_cache.cache_hits == 0
        assert no_slot.false_cache_hits_served > 0
        assert nr.false_cache_hits_served == 0
        assert nr.false_cache_hits_prevented >= 4

        # Cache-floor paradox solver & thinking-control invariants
        assert nr.total_cached_tokens > no_floor.total_cached_tokens
        assert no_think.total_thinking_tokens > nr.total_thinking_tokens


class TestLiveProbeAndFastAPIBenchmarkEndpoints:
    """Verify simulated 4-call probe and FastAPI benchmark/probe routes."""

    def test_simulated_live_probe_4_calls(self, tmp_path: Path) -> None:
        probe_out = tmp_path / "probe.json"
        rep = run_live_probe(
            model_name="gemini-2.5-flash",
            simulate=True,
            output_path=probe_out,
        )
        assert probe_out.exists()
        assert rep.is_simulated is True
        assert len(rep.steps) == 4
        assert rep.steps[0].telemetry.cached_tokens == 0
        assert rep.steps[1].telemetry.cached_tokens > 0
        assert rep.steps[2].telemetry.cached_tokens == 0
        assert rep.cache_hit_verified_on_call_2 is True
        assert rep.cache_bust_verified_on_call_3 is True
        assert rep.thinking_delta_verified_on_call_4 is True

    def test_fastapi_benchmark_and_probe_endpoints(self, tmp_path: Path) -> None:
        app = create_app(
            db_path=tmp_path / "bench.db",
            cache_path=tmp_path / "bench_cache.json",
            benchmark_out_path=tmp_path / "latest_bench.json",
            probe_out_path=tmp_path / "latest_probe.json",
        )
        with TestClient(app) as client:
            # 404 before benchmark is run
            missing = client.get("/api/benchmark/latest")
            assert missing.status_code == 404

            # Run benchmark
            run_res = client.post(
                "/api/benchmark/run",
                json={
                    "alpha_cost_weight": 0.5,
                    "include_ablations": True,
                    "simulate": True,
                },
            )
            assert run_res.status_code == 200
            run_data = run_res.json()
            assert run_data["total_queries"] == 50
            assert len(run_data["results"]) == 8

            # Latest returns 200
            latest_res = client.get("/api/benchmark/latest")
            assert latest_res.status_code == 200
            assert latest_res.json()["total_queries"] == 50

            # Live probe in simulate mode
            probe_res = client.post(
                "/api/benchmark/live-probe",
                json={"model_name": "gemini-2.5-flash", "simulate": True},
            )
            assert probe_res.status_code == 200
            probe_data = probe_res.json()
            assert probe_data["is_simulated"] is True
            assert len(probe_data["steps"]) == 4
