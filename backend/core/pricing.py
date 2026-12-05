"""Model-generation capability and billing registry for Gemini families."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelProfile(BaseModel):
    """Static capability, cache-floor, and pricing specification for a Gemini model."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    generation: Literal["2.5", "3.x", "4.x"]
    thinking_mode: Literal["budget", "level"]
    supported_thinking_budgets: tuple[int, ...] = ()
    supported_thinking_levels: tuple[str, ...] = ()
    cache_floor: int = Field(..., gt=0)
    cache_discount: float = Field(..., ge=0.0, lt=1.0)
    input_cost_per_1m: float = Field(..., gt=0.0)
    output_cost_per_1m: float = Field(..., gt=0.0)
    tier: Literal["fast", "balanced", "heavy"]
    base_latency_ms: float = Field(..., gt=0.0)


MODEL_REGISTRY: dict[str, ModelProfile] = {
    "gemini-2.5-flash-lite": ModelProfile(
        model_name="gemini-2.5-flash-lite",
        generation="2.5",
        thinking_mode="budget",
        supported_thinking_budgets=(0, 512, 2048),
        cache_floor=2048,
        cache_discount=0.90,
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        tier="fast",
        base_latency_ms=320.0,
    ),
    "gemini-2.5-flash": ModelProfile(
        model_name="gemini-2.5-flash",
        generation="2.5",
        thinking_mode="budget",
        supported_thinking_budgets=(0, 512, 2048),
        cache_floor=2048,
        cache_discount=0.90,
        input_cost_per_1m=0.30,
        output_cost_per_1m=2.50,
        tier="balanced",
        base_latency_ms=550.0,
    ),
    "gemini-3.1-flash-lite": ModelProfile(
        model_name="gemini-3.1-flash-lite",
        generation="3.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        cache_floor=4096,
        cache_discount=0.90,
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.50,
        tier="fast",
        base_latency_ms=360.0,
    ),
    "gemini-3.5-flash-lite": ModelProfile(
        model_name="gemini-3.5-flash-lite",
        generation="3.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        cache_floor=1024,
        cache_discount=0.90,
        input_cost_per_1m=0.20,
        output_cost_per_1m=1.20,
        tier="fast",
        base_latency_ms=340.0,
    ),
    "gemini-3.5-flash": ModelProfile(
        model_name="gemini-3.5-flash",
        generation="3.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        cache_floor=2048,
        cache_discount=0.90,
        input_cost_per_1m=0.30,
        output_cost_per_1m=2.50,
        tier="balanced",
        base_latency_ms=520.0,
    ),
    "gemini-3.6-flash": ModelProfile(
        model_name="gemini-3.6-flash",
        generation="3.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        cache_floor=4096,
        cache_discount=0.90,
        input_cost_per_1m=0.45,
        output_cost_per_1m=3.00,
        tier="heavy",
        base_latency_ms=780.0,
    ),
    "gemini-3.8-flash": ModelProfile(
        model_name="gemini-3.8-flash",
        generation="3.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH"),
        cache_floor=4096,
        cache_discount=0.90,
        input_cost_per_1m=0.30,
        output_cost_per_1m=2.50,
        tier="balanced",
        base_latency_ms=580.0,
    ),
    "gemini-4-neon": ModelProfile(
        model_name="gemini-4-neon",
        generation="4.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        cache_floor=4096,
        cache_discount=0.95,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        tier="heavy",
        base_latency_ms=1450.0,
    ),
    "gemini-4-hydrogen": ModelProfile(
        model_name="gemini-4-hydrogen",
        generation="4.x",
        thinking_mode="level",
        supported_thinking_levels=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        cache_floor=4096,
        cache_discount=0.95,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        tier="heavy",
        base_latency_ms=1600.0,
    ),
}


def normalize_model_name(model_name: str) -> str:
    """Normalize optional provider prefixes such as 'models/'."""
    cleaned = model_name.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/"):]
    return cleaned


def get_model_profile(model_name: str) -> ModelProfile:
    """Look up a registered Gemini model profile, raising ValueError if unknown."""
    normalized = normalize_model_name(model_name)
    if normalized not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported model '{model_name}'. Registered models: {available}"
        )
    return MODEL_REGISTRY[normalized]


def calculate_exact_cost_usd(
    model_name: str,
    prompt_tokens: int,
    cached_tokens: int,
    visible_output_tokens: int,
    thinking_tokens: int,
) -> float:
    """Compute exact USD cost separating cached input, uncached input, and thinking output.

    Hidden thinking tokens are billed at the model's standard output token rate.
    """
    if any(
        val < 0
        for val in (
            prompt_tokens,
            cached_tokens,
            visible_output_tokens,
            thinking_tokens,
        )
    ):
        raise ValueError("Token counts cannot be negative")

    profile = get_model_profile(model_name)
    effective_cached = min(cached_tokens, prompt_tokens)
    uncached_input = max(0, prompt_tokens - effective_cached)

    cached_input_rate = (1.0 - profile.cache_discount) * profile.input_cost_per_1m
    uncached_input_cost = (uncached_input / 1_000_000.0) * profile.input_cost_per_1m
    cached_input_cost = (effective_cached / 1_000_000.0) * cached_input_rate
    total_output_tokens = visible_output_tokens + thinking_tokens
    output_cost = (total_output_tokens / 1_000_000.0) * profile.output_cost_per_1m

    return round(uncached_input_cost + cached_input_cost + output_cost, 10)
