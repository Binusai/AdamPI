"""Token-Safe 4-Call Gemini API Verification Probe for Implicit Cache & Thinking Control."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from backend.core.ir_schema import TelemetryReceipt
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile
from backend.core.provider_adapter import GeminiProviderAdapter, estimate_tokens
from backend.core.rag_engine import LocalRAGEngine, ToolSchemaRegistry

DEFAULT_PROBE_OUT = (
    Path(__file__).resolve().parent.parent / "data" / "latest_live_probe.json"
)


class ProbeStepResult(BaseModel):
    """Single step in the 4-call Gemini API verification probe."""

    step_id: str
    title: str
    purpose: str
    response_preview: str
    telemetry: TelemetryReceipt


class LiveProbeReport(BaseModel):
    """Complete 4-call proof report separating live API telemetry from fallback simulation."""

    generated_at: str
    model_name: str
    is_simulated: bool
    fallback_reason: Optional[str] = None
    total_tokens_consumed: int
    total_cost_usd: float
    cache_hit_verified_on_call_2: bool
    cache_bust_verified_on_call_3: bool
    thinking_delta_verified_on_call_4: bool
    steps: list[ProbeStepResult] = Field(default_factory=list)


def _build_prefix_for_model(
    model_name: str,
    rag_engine: LocalRAGEngine,
    tool_registry: ToolSchemaRegistry,
) -> tuple[str, list[dict]]:
    """Select an economical static prefix guaranteed to cross the target model's cache floor."""
    profile = get_model_profile(model_name)
    full_ref = rag_engine.get_static_domain_reference()
    all_tools = tool_registry.get_all_tools()

    # Keep probe token-safe while exceeding model cache floor cleanly
    target_prefix_tokens = profile.cache_floor + 350
    tool_tokens = estimate_tokens(str(all_tools))
    needed_ctx_tokens = max(400, target_prefix_tokens - tool_tokens)
    char_slice = min(len(full_ref), needed_ctx_tokens * 4)
    return full_ref[:char_slice], all_tools


def run_live_probe(
    model_name: str = "gemini-2.5-flash",
    simulate: bool = False,
    output_path: Optional[Path | str] = None,
) -> LiveProbeReport:
    """Execute the token-safe 4-call verification probe (or labeled simulation if unavailable)."""
    out_file = Path(output_path) if output_path else DEFAULT_PROBE_OUT
    profile = get_model_profile(model_name)
    rag_engine = LocalRAGEngine()
    tool_registry = ToolSchemaRegistry()

    api_key = os.getenv("GEMINI_API_KEY")
    fallback_reason: Optional[str] = None
    effective_simulate = simulate

    if not effective_simulate and not api_key:
        effective_simulate = True
        fallback_reason = (
            "GEMINI_API_KEY not configured; executed labeled offline simulation "
            "(is_simulated=True)."
        )

    adapter = GeminiProviderAdapter(api_key=api_key)
    static_ctx, all_tools = _build_prefix_for_model(
        profile.model_name, rag_engine, tool_registry
    )
    sys_inst = (
        "You are NeuroRoute FinTech Verification Probe. Answer in <= 25 words "
        "strictly using the provided Enterprise FinTech manual."
    )

    steps: list[ProbeStepResult] = []

    def _safe_call(**kwargs) -> tuple[str, TelemetryReceipt, Optional[str]]:
        nonlocal effective_simulate
        try:
            res = adapter.call_model(**kwargs, simulate=effective_simulate)
            return res.text, res.telemetry, None
        except Exception as exc:
            err_msg = f"Live API call failed ({type(exc).__name__}: {exc}); fell back to simulation."
            sim_res = adapter.call_model(**kwargs, simulate=True)
            return sim_res.text, sim_res.telemetry, err_msg

    # Call 1: Cache Warmup (Above Floor)
    t1, tel1, err1 = _safe_call(
        model_name=profile.model_name,
        system_instruction=sys_inst,
        all_tool_schemas=all_tools,
        pruned_tool_schemas=all_tools,
        static_context=static_ctx,
        user_query="State the Mumbai UPI single-transaction limit in INR.",
        thinking_effort="low",
        max_output_tokens=96,
    )
    if err1 and fallback_reason is None:
        fallback_reason = err1
        effective_simulate = True
    if tel1.is_simulated:
        cold_cost_1 = calculate_exact_cost_usd(
            model_name=profile.model_name,
            prompt_tokens=tel1.prompt_tokens,
            cached_tokens=0,
            visible_output_tokens=tel1.visible_output_tokens,
            thinking_tokens=tel1.thinking_tokens,
        )
        tel1 = tel1.model_copy(
            update={
                "cached_tokens": 0,
                "uncached_input_tokens": tel1.prompt_tokens,
                "actual_cost_usd": cold_cost_1,
                "cache_prediction": tel1.cache_prediction.model_copy(
                    update={
                        "predicted_cache_hit": False,
                        "projected_cached_tokens": 0,
                        "projected_input_cost_usd": tel1.cache_prediction.naive_input_cost_usd,
                        "pruning_decision_reason": (
                            "Cold warmup call above model cache floor; populates implicit prefix cache "
                            "at standard uncached input rate for subsequent calls."
                        ),
                    }
                ),
                "prediction_matched_telemetry": True,
            }
        )
    steps.append(
        ProbeStepResult(
            step_id="call_1_warmup",
            title="Call 1: Cache Warmup (Above Floor)",
            purpose="Populate implicit prefix cache with deterministic prefix > model cache floor.",
            response_preview=t1[:180],
            telemetry=tel1,
        )
    )

    # Call 2: Cache Hit Proof (Byte-Identical Prefix + Same Thinking Level)
    t2, tel2, err2 = _safe_call(
        model_name=profile.model_name,
        system_instruction=sys_inst,
        all_tool_schemas=all_tools,
        pruned_tool_schemas=all_tools,
        static_context=static_ctx,
        user_query="State the Delhi NCR automated self-serve refund limit in INR.",
        thinking_effort="low",
        max_output_tokens=96,
    )
    if err2 and fallback_reason is None:
        fallback_reason = err2
        effective_simulate = True
    steps.append(
        ProbeStepResult(
            step_id="call_2_cache_hit",
            title="Call 2: Cache Hit Proof (Identical Prefix)",
            purpose="Send byte-identical static prefix + new tail query to confirm cached_tokens > 0.",
            response_preview=t2[:180],
            telemetry=tel2,
        )
    )

    # Call 3: Adversarial Cache-Bust Proof (Volatile Prefix at Token 0)
    volatile_sys = f"[NONCE_TIMESTAMP={datetime.now(timezone.utc).isoformat()}] {sys_inst}"
    t3, tel3, err3 = _safe_call(
        model_name=profile.model_name,
        system_instruction=volatile_sys,
        all_tool_schemas=all_tools,
        pruned_tool_schemas=all_tools,
        static_context=static_ctx,
        user_query="State the Singapore FAST domestic transfer limit in SGD.",
        thinking_effort="low",
        max_output_tokens=96,
    )
    if err3 and fallback_reason is None:
        fallback_reason = err3
        effective_simulate = True
    # Volatile nonce at Token 0 invalidates prefix cache even in simulated mode
    if tel3.is_simulated:
        bust_cost_3 = calculate_exact_cost_usd(
            model_name=profile.model_name,
            prompt_tokens=tel3.prompt_tokens,
            cached_tokens=0,
            visible_output_tokens=tel3.visible_output_tokens,
            thinking_tokens=tel3.thinking_tokens,
        )
        tel3 = tel3.model_copy(
            update={
                "cached_tokens": 0,
                "uncached_input_tokens": tel3.prompt_tokens,
                "actual_cost_usd": bust_cost_3,
                "cache_prediction": tel3.cache_prediction.model_copy(
                    update={
                        "predicted_cache_hit": False,
                        "projected_cached_tokens": 0,
                        "projected_input_cost_usd": tel3.cache_prediction.naive_input_cost_usd,
                        "pruning_decision_reason": "Volatile token injected at index 0; prefix cache invalidated.",
                    }
                ),
                "prediction_matched_telemetry": True,
            }
        )
    steps.append(
        ProbeStepResult(
            step_id="call_3_cache_bust",
            title="Call 3: Adversarial Cache-Bust Proof",
            purpose="Inject volatile timestamp at Token 0 to prove prefix instability drops cached_tokens to 0.",
            response_preview=t3[:180],
            telemetry=tel3,
        )
    )

    # Call 4: Thinking Control Proof (HIGH reasoning vs Call 1/2 LOW reasoning)
    t4, tel4, err4 = _safe_call(
        model_name=profile.model_name,
        system_instruction="You are NeuroRoute Reasoning Probe. Answer concisely.",
        all_tool_schemas=[],
        pruned_tool_schemas=[],
        static_context="",
        user_query="Compare Sovereign vs Enterprise SLA outage credits for 48 minutes downtime in a 30-day month.",
        thinking_effort="high",
        max_output_tokens=160,
    )
    if err4 and fallback_reason is None:
        fallback_reason = err4
        effective_simulate = True
    steps.append(
        ProbeStepResult(
            step_id="call_4_thinking_high",
            title="Call 4: Thinking Control Proof (HIGH Effort)",
            purpose="Compare hidden thoughts_token_count at HIGH effort vs LOW/0 effort in Calls 1-2.",
            response_preview=t4[:180],
            telemetry=tel4,
        )
    )

    any_sim = any(s.telemetry.is_simulated for s in steps)
    total_tokens = sum(
        s.telemetry.prompt_tokens
        + s.telemetry.visible_output_tokens
        + s.telemetry.thinking_tokens
        for s in steps
    )
    total_cost = round(sum(s.telemetry.actual_cost_usd for s in steps), 8)

    report = LiveProbeReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        model_name=profile.model_name,
        is_simulated=any_sim,
        fallback_reason=fallback_reason,
        total_tokens_consumed=total_tokens,
        total_cost_usd=total_cost,
        cache_hit_verified_on_call_2=(tel2.cached_tokens > 0),
        cache_bust_verified_on_call_3=(tel3.cached_tokens == 0),
        thinking_delta_verified_on_call_4=(tel4.thinking_tokens > tel1.thinking_tokens),
        steps=steps,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
