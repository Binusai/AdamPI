import { Sliders } from "lucide-react";

export default function AdaptiveBudgetPanel({
  budget,
  compression,
  verifiedMetrics,
  confidence,
  telemetry,
}) {
  if (!budget && !verifiedMetrics) return null;

  const origInputTok =
    compression && compression.original_tokens > 0
      ? compression.original_tokens
      : telemetry?.prompt_tokens ?? 0;
  const compInputTok =
    compression && compression.original_tokens > 0
      ? compression.compressed_tokens
      : telemetry?.prompt_tokens ?? 0;
  const compPct = compression?.compression_pct ?? 0;
  const compSavedUsd = compression?.estimated_cost_saved_usd ?? 0;

  const thinkingDisplay = budget?.thinking_param
    ? Object.entries(budget.thinking_param)
        .map(([k, v]) => `${k}=${v}`)
        .join(", ")
    : "default";

  const cpvaDisplay =
    verifiedMetrics?.cost_per_verified_answer_usd !== null &&
    verifiedMetrics?.cost_per_verified_answer_usd !== undefined
      ? `$${verifiedMetrics.cost_per_verified_answer_usd.toFixed(6)}`
      : "Unverified (N/A)";

  const allDecisions = [
    ...(budget?.decisions || []),
    ...(compression?.decisions || []),
  ];

  return (
    <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-[#0071e3]" strokeWidth={1.5} />
          <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
            Adaptive Inference Budget Controller
          </h3>
          {budget?.complexity_tier && (
            <span className="rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2.5 py-0.5 font-mono text-[11px] text-[#6e6e73]">
              tier: {budget.complexity_tier}
            </span>
          )}
        </div>

        <span
          className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${
            verifiedMetrics?.verification_passed
              ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
              : "border-[#fecaca] bg-[#fef2f2] text-[#b91c1c]"
          }`}
        >
          CPVA: {cpvaDisplay}
        </span>
      </div>

      {/* 10 Core VQ-IBC Metrics Grid */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            1. Original Input
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#1d1d1f]">
            {origInputTok.toLocaleString()} tok
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            2. Compressed Input
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#1d1d1f]">
            {compInputTok.toLocaleString()} tok
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            3. Compression Saved
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#15803d]">
            {compPct.toFixed(1)}% (${compSavedUsd.toFixed(6)})
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            4. Thinking Control
          </div>
          <div className="mt-1 truncate font-mono text-xs font-semibold text-[#1d1d1f]">
            {thinkingDisplay}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            5. Max Output Budget
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#1d1d1f]">
            {budget?.max_output_tokens ?? 1024} tok
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            6. Estimated Cost
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#6e6e73]">
            ${(verifiedMetrics?.estimated_cost_usd ?? 0).toFixed(6)}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            7. Actual Cost
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#1d1d1f]">
            ${(verifiedMetrics?.actual_cost_usd ?? telemetry?.actual_cost_usd ?? 0).toFixed(6)}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            8. Verification
          </div>
          <div
            className={`mt-1 font-mono text-sm font-semibold ${
              verifiedMetrics?.verification_passed ? "text-[#15803d]" : "text-[#b91c1c]"
            }`}
          >
            {confidence?.verdict || (verifiedMetrics?.verification_passed ? "PASS" : "FAIL")}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            9. Escalation
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#1d1d1f]">
            {verifiedMetrics?.escalated ? "Yes (Heavy)" : "No"}
          </div>
        </div>

        <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3">
          <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73]">
            10. Cost / Verified
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[#15803d]">
            {cpvaDisplay}
          </div>
        </div>
      </div>

      {/* Real Execution Decision Rationale */}
      {allDecisions.length > 0 && (
        <div className="rounded-xl border border-[#e5e5ea] bg-[#fafafa] p-3.5">
          <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
            Controller Allocation &amp; Compression Decisions
          </div>
          <ul className="space-y-1 text-xs leading-relaxed text-[#1d1d1f]">
            {allDecisions.map((d, idx) => (
              <li key={idx} className="flex gap-2">
                <span className="font-mono text-[#0071e3]">•</span>
                <span>{d}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
