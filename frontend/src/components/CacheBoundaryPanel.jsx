import { CheckCircle2, Layers, AlertCircle } from "lucide-react";

export default function CacheBoundaryPanel({ telemetry }) {
  if (!telemetry?.cache_prediction) return null;

  const pred = telemetry.cache_prediction;
  const isLocalMicroCache = telemetry.model_used === "semantic-micro-cache";
  const floor = pred.model_cache_floor_tokens || 0;
  const prefixTokens = pred.estimated_static_prefix_tokens || 0;
  const rawPctOfFloor = floor > 0 ? Math.round((prefixTokens / floor) * 100) : 0;
  const barWidth =
    floor > 0 ? Math.min(100, Math.round((prefixTokens / (floor * 1.25)) * 100)) : 0;
  const floorMarkerPct =
    floor > 0 ? Math.round((floor / (floor * 1.25)) * 100) : 80;
  const matched = telemetry.prediction_matched_telemetry;

  return (
    <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#0071e3]" strokeWidth={1.5} />
          <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
            Pre-Call Cache Boundary Inspector
          </h3>
          <span className="rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2.5 py-0.5 font-mono text-[11px] text-[#6e6e73]">
            {pred.model_name}
          </span>
        </div>

        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
            matched
              ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
              : "border-[#fde68a] bg-[#fffbeb] text-[#b45309]"
          }`}
        >
          {matched ? (
            <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={1.5} />
          ) : (
            <AlertCircle className="h-3.5 w-3.5" strokeWidth={1.5} />
          )}
          {matched ? "Prediction Matched Telemetry" : "Prediction Mismatch"}
        </span>
      </div>

      {/* Threshold Progress Bar or Local Short-Circuit Banner */}
      {isLocalMicroCache ? (
        <div className="mb-3 rounded-xl border border-[#bbf7d0] bg-[#f0fdf4] p-3.5">
          <div className="text-xs font-semibold text-[#15803d]">
            Short-Circuited Locally (No LLM API Call)
          </div>
          <p className="mt-0.5 text-xs text-[#166534]">
            Served directly from the Entity-Verified Semantic Micro-Cache before prefix serialization
            or provider dispatch.
          </p>
        </div>
      ) : (
        <div className="mb-3 rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3.5">
          <div className="mb-2 flex items-center justify-between font-mono text-xs">
            <span className="text-[#6e6e73]">
              Static Prefix:{" "}
              <strong className="text-[#1d1d1f]">{prefixTokens.toLocaleString()}</strong> tokens
            </span>
            <span className="text-[#6e6e73]">
              Model Cache Floor:{" "}
              <strong className="text-[#1d1d1f]">{floor.toLocaleString()}</strong> tokens (
              {rawPctOfFloor}%)
            </span>
          </div>
          <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-[#e5e5ea]">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                pred.predicted_cache_hit ? "bg-[#0071e3]" : "bg-[#b45309]"
              }`}
              style={{ width: `${barWidth}%` }}
            />
            <div
              title={`Cache Floor: ${floor} tokens`}
              className="absolute top-0 bottom-0 w-0.5 bg-[#1d1d1f]"
              style={{ left: `${floorMarkerPct}%` }}
            />
          </div>
        </div>
      )}

      {/* Paradox Decision Explanation */}
      <div className="mb-3 rounded-xl border border-[#e5e5ea] bg-[#fafafa] p-3 text-xs">
        <div className="mb-1 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
            Pruning vs. Cache-Floor Paradox
          </span>
          <span
            className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium ${
              isLocalMicroCache
                ? "border-[#d2d2d7] bg-white text-[#6e6e73]"
                : pred.pruning_applied
                ? "border-[#bfdbfe] bg-[#eff6ff] text-[#0071e3]"
                : "border-[#d2d2d7] bg-[#1d1d1f] text-white"
            }`}
          >
            {isLocalMicroCache
              ? "Bypassed (Local Hit)"
              : pred.pruning_applied
              ? "Tools Pruned"
              : "Full Sorted Schemas Retained"}
          </span>
        </div>
        <p className="leading-relaxed text-[#1d1d1f]">{pred.pruning_decision_reason}</p>
      </div>

      {/* Side-by-side Prediction vs Measured Reality */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
            Pre-Call Prediction
          </div>
          <div className="mt-1.5 flex items-baseline justify-between font-mono">
            <span
              className={`text-sm font-semibold ${
                isLocalMicroCache
                  ? "text-[#15803d]"
                  : pred.predicted_cache_hit
                  ? "text-[#0071e3]"
                  : "text-[#b45309]"
              }`}
            >
              {isLocalMicroCache
                ? "LOCAL CACHE"
                : pred.predicted_cache_hit
                ? "YES · CACHE HIT"
                : "NO · BELOW FLOOR"}
            </span>
            <span className="text-xs text-[#1d1d1f]">
              {pred.projected_cached_tokens.toLocaleString()} tok
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6e6e73]">
            Proj. Input: ${pred.projected_input_cost_usd.toFixed(6)} vs Naive $
            {pred.naive_input_cost_usd.toFixed(6)}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
            Actual Telemetry (
            {isLocalMicroCache
              ? "Local Cache"
              : telemetry.is_simulated
              ? "Simulated"
              : "Live API"}
            )
          </div>
          <div className="mt-1.5 flex items-baseline justify-between font-mono">
            <span
              className={`text-sm font-semibold ${
                isLocalMicroCache || telemetry.cached_tokens > 0
                  ? "text-[#15803d]"
                  : "text-[#1d1d1f]"
              }`}
            >
              {isLocalMicroCache
                ? "$0.000000"
                : telemetry.cached_tokens > 0
                ? "CACHED"
                : "0 CACHED"}
            </span>
            <span className="text-xs text-[#1d1d1f]">
              {telemetry.cached_tokens.toLocaleString()} tok
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6e6e73]">
            Total Measured Cost: ${telemetry.actual_cost_usd.toFixed(6)}
          </div>
        </div>
      </div>
    </div>
  );
}
