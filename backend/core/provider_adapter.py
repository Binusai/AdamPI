"""Cache-Boundary Compiler and Generation-Aware Gemini API Adapter."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Optional

import httpx
from pydantic import BaseModel, ConfigDict

from backend.core.ir_schema import CachePrediction, TelemetryReceipt
from backend.core.pricing import calculate_exact_cost_usd, get_model_profile

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - handled cleanly if SDK not installed
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


class SerializedRequest(BaseModel):
    """Canonical byte-deterministic payload ready for provider dispatch."""

    model_config = ConfigDict(frozen=True)

    system_instruction: str
    static_prefix: str
    dynamic_tail: str
    full_contents: str
    static_prefix_sha256: str


class ProviderCallResult(BaseModel):
    """Normalized model output paired with ground-truth billing telemetry."""

    text: str
    telemetry: TelemetryReceipt
    serialized_request: SerializedRequest


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _canonical_tool_block(tool_schemas: list[dict[str, Any]]) -> str:
    """Sort tools lexicographically by name and serialize with sorted JSON keys."""
    if not tool_schemas:
        return ""

    def _tool_sort_key(schema: dict[str, Any]) -> str:
        if "name" in schema:
            return str(schema["name"])
        if "function" in schema and isinstance(schema["function"], dict):
            return str(schema["function"].get("name", ""))
        return json.dumps(schema, sort_keys=True, separators=(",", ":"))

    sorted_tools = sorted(tool_schemas, key=_tool_sort_key)
    return json.dumps(sorted_tools, sort_keys=True, separators=(",", ":"))


def serialize_canonical_request(
    system_instruction: str,
    tool_schemas: list[dict[str, Any]],
    static_context: str,
    user_query: str,
) -> SerializedRequest:
    """Serialize static prefix deterministically with dynamic user query strictly at tail.

    Prefix order:
      1. system_instruction
      2. lexicographically sorted tool schemas (with sorted JSON keys)
      3. static reference context block
      4. dynamic user query strictly at the very end (no timestamps/UUIDs in prefix)
    """
    clean_sys = system_instruction.strip()
    tool_block = _canonical_tool_block(tool_schemas)
    clean_ctx = static_context.strip()
    clean_query = user_query.strip()

    prefix_sections: list[str] = []
    if clean_sys:
        prefix_sections.append(f"[SYSTEM_INSTRUCTION]\n{clean_sys}")
    if tool_block:
        prefix_sections.append(f"[TOOL_SCHEMAS]\n{tool_block}")
    if clean_ctx:
        prefix_sections.append(f"[STATIC_CONTEXT]\n{clean_ctx}")

    static_prefix = "\n\n".join(prefix_sections)
    dynamic_tail = f"[USER_QUERY]\n{clean_query}"
    full_contents = (
        f"{static_prefix}\n\n{dynamic_tail}" if static_prefix else dynamic_tail
    )
    prefix_hash = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()

    return SerializedRequest(
        system_instruction=clean_sys,
        static_prefix=static_prefix,
        dynamic_tail=dynamic_tail,
        full_contents=full_contents,
        static_prefix_sha256=prefix_hash,
    )


def solve_cache_boundary(
    model_name: str,
    base_static_tokens: int,
    all_tools_tokens: int,
    pruned_tools_tokens: int,
    dynamic_tokens: int,
) -> CachePrediction:
    """Solve the Pruning vs. Cache-Floor Paradox before calling the provider API.

    Evaluates whether aggressive tool-schema pruning would drop the static prefix
    below the model's implicit cache floor and destroy the 90-95% input cache discount.
    """
    if any(
        v < 0
        for v in (
            base_static_tokens,
            all_tools_tokens,
            pruned_tools_tokens,
            dynamic_tokens,
        )
    ):
        raise ValueError("Token counts for cache boundary solver cannot be negative")
    if pruned_tools_tokens > all_tools_tokens:
        raise ValueError("pruned_tools_tokens cannot exceed all_tools_tokens")

    profile = get_model_profile(model_name)
    cache_floor = profile.cache_floor
    rate_in = profile.input_cost_per_1m
    rate_cached = (1.0 - profile.cache_discount) * rate_in

    full_prefix_tokens = base_static_tokens + all_tools_tokens
    pruned_prefix_tokens = base_static_tokens + pruned_tools_tokens

    naive_input_cost_usd = round(
        ((full_prefix_tokens + dynamic_tokens) / 1_000_000.0) * rate_in, 10
    )

    # Case C: Even after pruning, the prefix still clears the model cache floor.
    if pruned_prefix_tokens >= cache_floor:
        projected_cost = (
            (pruned_prefix_tokens * rate_cached) + (dynamic_tokens * rate_in)
        ) / 1_000_000.0
        return CachePrediction(
            model_name=profile.model_name,
            estimated_static_prefix_tokens=pruned_prefix_tokens,
            model_cache_floor_tokens=cache_floor,
            pruning_applied=True,
            pruning_decision_reason=(
                f"Pruned prefix ({pruned_prefix_tokens} tokens) still crosses cache floor "
                f"({cache_floor}); pruning applied while preserving "
                f"{int(profile.cache_discount * 100)}% cache discount."
            ),
            predicted_cache_hit=True,
            projected_cached_tokens=pruned_prefix_tokens,
            projected_input_cost_usd=round(projected_cost, 10),
            naive_input_cost_usd=naive_input_cost_usd,
        )

    # Case A (Paradox Zone): Full sorted tools cross the floor, but pruning drops below it.
    if full_prefix_tokens >= cache_floor and pruned_prefix_tokens < cache_floor:
        cost_keep_usd = (
            (full_prefix_tokens * rate_cached) + (dynamic_tokens * rate_in)
        ) / 1_000_000.0
        cost_prune_usd = (
            (pruned_prefix_tokens + dynamic_tokens) * rate_in
        ) / 1_000_000.0

        if cost_keep_usd < cost_prune_usd:
            return CachePrediction(
                model_name=profile.model_name,
                estimated_static_prefix_tokens=full_prefix_tokens,
                model_cache_floor_tokens=cache_floor,
                pruning_applied=False,
                pruning_decision_reason=(
                    f"Paradox resolved: pruning to {pruned_prefix_tokens} tokens would drop "
                    f"below {profile.model_name} cache floor ({cache_floor}) and cost "
                    f"${cost_prune_usd:.6f}; retaining full sorted tools ({full_prefix_tokens} "
                    f"tokens) preserves {int(profile.cache_discount * 100)}% cache discount "
                    f"at ${cost_keep_usd:.6f}."
                ),
                predicted_cache_hit=True,
                projected_cached_tokens=full_prefix_tokens,
                projected_input_cost_usd=round(cost_keep_usd, 10),
                naive_input_cost_usd=naive_input_cost_usd,
            )

        return CachePrediction(
            model_name=profile.model_name,
            estimated_static_prefix_tokens=pruned_prefix_tokens,
            model_cache_floor_tokens=cache_floor,
            pruning_applied=True,
            pruning_decision_reason=(
                f"Paradox evaluated: pruned uncached cost (${cost_prune_usd:.6f}) <= "
                f"cached full cost (${cost_keep_usd:.6f}); pruning applied."
            ),
            predicted_cache_hit=False,
            projected_cached_tokens=0,
            projected_input_cost_usd=round(cost_prune_usd, 10),
            naive_input_cost_usd=naive_input_cost_usd,
        )

    # Case B: Even with all tools, static prefix is below the model cache floor.
    cost_subfloor_usd = (
        (pruned_prefix_tokens + dynamic_tokens) * rate_in
    ) / 1_000_000.0
    return CachePrediction(
        model_name=profile.model_name,
        estimated_static_prefix_tokens=pruned_prefix_tokens,
        model_cache_floor_tokens=cache_floor,
        pruning_applied=True,
        pruning_decision_reason=(
            f"Prefix below model cache floor ({full_prefix_tokens} < {cache_floor}); "
            "pruning applied to reduce raw input spend."
        ),
        predicted_cache_hit=False,
        projected_cached_tokens=0,
        projected_input_cost_usd=round(cost_subfloor_usd, 10),
        naive_input_cost_usd=naive_input_cost_usd,
    )


def build_thinking_config(model_name: str, effort: str = "low") -> dict[str, Any]:
    """Emit generation-safe thinking parameters for Gemini 2.5 vs 3.x/4.x models.

    Guarantees zero cross-generation leaks (never sends thinking_budget to 3.x/4.x
    and never sends thinking_level to 2.5).
    """
    profile = get_model_profile(model_name)
    normalized = effort.strip().lower()

    if profile.thinking_mode == "budget":
        budget_map = {
            "none": 0,
            "minimal": 0,
            "low": 0,
            "medium": 512,
            "high": 2048,
            "xhigh": 2048,
        }
        budget = budget_map.get(normalized, 512)
        return {"thinking_budget": budget}

    level_map = {
        "none": "LOW",
        "minimal": "LOW",
        "low": "LOW",
        "medium": "MEDIUM",
        "high": "HIGH",
        "xhigh": "XHIGH" if "XHIGH" in profile.supported_thinking_levels else "HIGH",
    }
    level = level_map.get(normalized, "MEDIUM")
    if level not in profile.supported_thinking_levels:
        level = profile.supported_thinking_levels[0]
    return {"thinking_level": level}


class GeminiProviderAdapter:
    """Executes compiled requests against Gemini (or OpenAI-compatible gateways) and extracts telemetry."""

    _HIDEVS_MODEL_MAP = {
        "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite": "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
        "gemini-2.5-flash": "gemini-3.5-flash",
        "gemini-3.5-flash": "gemini-3.5-flash",
        "gemini-3.8-flash": "gemini-3.5-flash",
        "gemini-3.6-flash": "gemini-3.6-flash",
        "gemini-4-neon": "gemini-3.6-flash",
        "gemini-4-hydrogen": "gemini-3.6-flash",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        allow_gateway_fallback: bool = True,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.allow_gateway_fallback = allow_gateway_fallback and (api_key is None)
        self.hidevs_key = os.getenv("HIDEVS_API_KEY") or ""
        self.hidevs_base_url = (
            os.getenv("HIDEVS_BASE_URL") or "https://llm.hidevs.xyz/v1"
        ).rstrip("/")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY") or ""
        self.groq_key = os.getenv("GROQ_API_KEY") or ""

    def has_live_provider(self) -> tuple[bool, str]:
        """Return (is_live, provider_label) for UI honesty banners."""
        if self.api_key:
            return True, "google_gemini"
        if self.allow_gateway_fallback and self.hidevs_key:
            return True, "hidevs_gemini_gateway"
        if self.allow_gateway_fallback and self.openrouter_key:
            return True, "openrouter_gateway"
        if self.allow_gateway_fallback and self.groq_key:
            return True, "groq_gateway"
        return False, "offline_simulation"

    def _resolve_gateways(self, requested_model: str) -> list[tuple[str, str, str]]:
        """Return ordered failover list of (base_url, bearer_key, mapped_model) targets."""
        if not self.allow_gateway_fallback:
            return []
        targets: list[tuple[str, str, str]] = []
        if self.hidevs_key:
            mapped = self._HIDEVS_MODEL_MAP.get(requested_model, "gemini-3.5-flash-lite")
            targets.append((self.hidevs_base_url, self.hidevs_key, mapped))
        if self.groq_key:
            groq_model = (
                "openai/gpt-oss-120b"
                if any(k in requested_model for k in ("3.6", "heavy", "4-", "pro"))
                else "qwen/qwen3.8-27b"
            )
            targets.append(("https://api.groq.com/openai/v1", self.groq_key, groq_model))
        if self.openrouter_key:
            targets.append(
                ("https://openrouter.ai/api/v1", self.openrouter_key, "openrouter/free")
            )
        return targets

    def _resolve_gateway(self, requested_model: str) -> Optional[tuple[str, str, str]]:
        """Resolve primary (base_url, bearer_key, mapped_model) for OpenAI-compatible gateways."""
        targets = self._resolve_gateways(requested_model)
        return targets[0] if targets else None

    def _call_openai_gateway(
        self,
        base_url: str,
        bearer_key: str,
        gateway_model: str,
        billing_model_name: str,
        serialized: SerializedRequest,
        cache_prediction: CachePrediction,
        thinking_param: dict[str, Any],
        max_output_tokens: int,
        temperature: float,
    ) -> ProviderCallResult:
        """Invoke an OpenAI-compatible live endpoint (e.g. HiDevs Gemini Gateway) via httpx."""
        messages: list[dict[str, str]] = []
        if serialized.static_prefix:
            messages.append({"role": "system", "content": serialized.static_prefix})
        messages.append({"role": "user", "content": serialized.dynamic_tail})

        effective_max_tokens = (
            max(256, max_output_tokens)
            if gateway_model.startswith("openai/gpt-oss")
            else max_output_tokens
        )
        payload: dict[str, Any] = {
            "model": gateway_model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {bearer_key}",
            "Content-Type": "application/json",
        }

        started = time.perf_counter()
        resp = httpx.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=30.0,
        )
        resp.raise_for_status()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        data = resp.json()

        choices = data.get("choices") or []
        text = ""
        if choices:
            text = (choices[0].get("message") or {}).get("content") or ""

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        thinking_tokens = int(comp_details.get("reasoning_tokens") or 0)
        visible_output_tokens = max(0, completion_tokens - thinking_tokens)
        uncached_input_tokens = max(0, prompt_tokens - cached_tokens)

        cost_model = (
            gateway_model
            if gateway_model in {"gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"}
            else billing_model_name
        )
        actual_cost_usd = calculate_exact_cost_usd(
            model_name=cost_model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
        )

        receipt = TelemetryReceipt(
            model_used=gateway_model,
            thinking_param_sent=thinking_param,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            uncached_input_tokens=uncached_input_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            actual_cost_usd=actual_cost_usd,
            latency_ms=latency_ms,
            cache_prediction=cache_prediction,
            prediction_matched_telemetry=(
                cache_prediction.predicted_cache_hit == (cached_tokens > 0)
            ),
            is_simulated=False,
        )
        return ProviderCallResult(
            text=text,
            telemetry=receipt,
            serialized_request=serialized,
        )

    def _build_generate_config(
        self,
        thinking_param: dict[str, Any],
        max_output_tokens: int,
        temperature: float,
    ) -> Any:
        if genai_types is None:
            return None

        thinking_cfg = None
        if "thinking_budget" in thinking_param:
            thinking_cfg = genai_types.ThinkingConfig(
                thinking_budget=int(thinking_param["thinking_budget"])
            )
        elif "thinking_level" in thinking_param:
            thinking_cfg = genai_types.ThinkingConfig(
                thinking_level=str(thinking_param["thinking_level"])
            )

        return genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=thinking_cfg,
        )

    def _simulate_call(
        self,
        model_name: str,
        serialized: SerializedRequest,
        cache_prediction: CachePrediction,
        thinking_param: dict[str, Any],
        effort: str,
    ) -> ProviderCallResult:
        """Deterministic offline simulation strictly marked is_simulated=True."""
        profile = get_model_profile(model_name)
        prompt_tokens = cache_prediction.estimated_static_prefix_tokens + estimate_tokens(
            serialized.dynamic_tail
        )
        cached_tokens = (
            cache_prediction.projected_cached_tokens
            if cache_prediction.predicted_cache_hit
            else 0
        )
        uncached_input_tokens = max(0, prompt_tokens - cached_tokens)
        visible_output_tokens = 96
        if effort.lower() in {"high", "xhigh"}:
            thinking_tokens = 384
        elif effort.lower() == "medium":
            thinking_tokens = 128
        else:
            thinking_tokens = 0

        cost_usd = calculate_exact_cost_usd(
            model_name=profile.model_name,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
        )
        receipt = TelemetryReceipt(
            model_used=profile.model_name,
            thinking_param_sent=thinking_param,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            uncached_input_tokens=uncached_input_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            actual_cost_usd=cost_usd,
            latency_ms=profile.base_latency_ms,
            cache_prediction=cache_prediction,
            prediction_matched_telemetry=(
                cache_prediction.predicted_cache_hit == (cached_tokens > 0)
            ),
            is_simulated=True,
        )
        return ProviderCallResult(
            text=f"[SIMULATED:{profile.model_name}] Compiled response for query.",
            telemetry=receipt,
            serialized_request=serialized,
        )

    def call_model(
        self,
        model_name: str,
        system_instruction: str,
        all_tool_schemas: list[dict[str, Any]],
        pruned_tool_schemas: list[dict[str, Any]],
        static_context: str,
        user_query: str,
        thinking_effort: str = "low",
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
        simulate: bool = False,
    ) -> ProviderCallResult:
        """Compile request boundary, invoke Gemini (or simulate), and return telemetry."""
        profile = get_model_profile(model_name)

        base_static_text = "\n\n".join(
            part for part in (system_instruction.strip(), static_context.strip()) if part
        )
        base_static_tokens = estimate_tokens(base_static_text)
        all_tools_tokens = estimate_tokens(_canonical_tool_block(all_tool_schemas))
        pruned_tools_tokens = estimate_tokens(_canonical_tool_block(pruned_tool_schemas))
        dynamic_tokens = estimate_tokens(user_query)

        cache_prediction = solve_cache_boundary(
            model_name=profile.model_name,
            base_static_tokens=base_static_tokens,
            all_tools_tokens=all_tools_tokens,
            pruned_tools_tokens=pruned_tools_tokens,
            dynamic_tokens=dynamic_tokens,
        )

        chosen_tools = (
            pruned_tool_schemas
            if cache_prediction.pruning_applied
            else all_tool_schemas
        )
        serialized = serialize_canonical_request(
            system_instruction=system_instruction,
            tool_schemas=chosen_tools,
            static_context=static_context,
            user_query=user_query,
        )
        thinking_param = build_thinking_config(profile.model_name, thinking_effort)

        if simulate:
            return self._simulate_call(
                model_name=profile.model_name,
                serialized=serialized,
                cache_prediction=cache_prediction,
                thinking_param=thinking_param,
                effort=thinking_effort,
            )

        if not self.api_key:
            gateways = self._resolve_gateways(profile.model_name)
            last_exc: Optional[Exception] = None
            for base_url, bearer_key, gw_model in gateways:
                try:
                    return self._call_openai_gateway(
                        base_url=base_url,
                        bearer_key=bearer_key,
                        gateway_model=gw_model,
                        billing_model_name=profile.model_name,
                        serialized=serialized,
                        cache_prediction=cache_prediction,
                        thinking_param=thinking_param,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                    )
                except Exception as exc:
                    last_exc = exc
                    continue

            if last_exc is not None:
                if os.getenv("NEUROROUTE_OFFLINE_FALLBACK", "false").lower() == "true":
                    return self._simulate_call(
                        model_name=profile.model_name,
                        serialized=serialized,
                        cache_prediction=cache_prediction,
                        thinking_param=thinking_param,
                        effort=thinking_effort,
                    )
                raise last_exc
            if os.getenv("NEUROROUTE_OFFLINE_FALLBACK", "false").lower() == "true":
                return self._simulate_call(
                    model_name=profile.model_name,
                    serialized=serialized,
                    cache_prediction=cache_prediction,
                    thinking_param=thinking_param,
                    effort=thinking_effort,
                )
            raise RuntimeError(
                "No live API key configured (GEMINI_API_KEY / HIDEVS_API_KEY) and simulate=False."
            )

        if genai is None:
            raise RuntimeError("google-genai package is not installed.")

        client = genai.Client(api_key=self.api_key)
        config = self._build_generate_config(
            thinking_param=thinking_param,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=profile.model_name,
                contents=serialized.full_contents,
                config=config,
            )
        except Exception:
            if os.getenv("NEUROROUTE_OFFLINE_FALLBACK", "false").lower() == "true":
                return self._simulate_call(
                    model_name=profile.model_name,
                    serialized=serialized,
                    cache_prediction=cache_prediction,
                    thinking_param=thinking_param,
                    effort=thinking_effort,
                )
            raise
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
        visible_output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        thinking_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
        uncached_input_tokens = max(0, prompt_tokens - cached_tokens)

        actual_cost_usd = calculate_exact_cost_usd(
            model_name=profile.model_name,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
        )

        receipt = TelemetryReceipt(
            model_used=profile.model_name,
            thinking_param_sent=thinking_param,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            uncached_input_tokens=uncached_input_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            actual_cost_usd=actual_cost_usd,
            latency_ms=latency_ms,
            cache_prediction=cache_prediction,
            prediction_matched_telemetry=(
                cache_prediction.predicted_cache_hit == (cached_tokens > 0)
            ),
            is_simulated=False,
        )
        return ProviderCallResult(
            text=getattr(response, "text", "") or "",
            telemetry=receipt,
            serialized_request=serialized,
        )
