import { useState } from "react";
import { Play, AlertTriangle, CheckCircle2 } from "lucide-react";
import { executeQuery } from "../api";
import DagVisualizer from "./DagVisualizer";
import CacheBoundaryPanel from "./CacheBoundaryPanel";
import AdaptiveBudgetPanel from "./AdaptiveBudgetPanel";

const SAMPLE_MULTI_TURN_HISTORY = [
  {
    role: "user",
    content: "Hi there! Hope your week is going well.",
  },
  {
    role: "assistant",
    content: "Hello! Happy to help with your FinTech compliance and SLA audit.",
  },
  {
    role: "user",
    content:
      "Important: we are auditing Q3 2026 Mumbai limits and must NOT waive PCI-DSS v4.0 rules.",
  },
  {
    role: "user",
    content:
      "Important: we are auditing Q3 2026 Mumbai limits and must NOT waive PCI-DSS v4.0 rules.",
  },
  {
    role: "user",
    content: "Also, did the team reserve conference room B for Friday lunch catering?",
  },
  {
    role: "assistant",
    content: "Yes, room B is reserved. Please let me know if you need anything else.",
  },
];

const PRESETS = [
  {
    id: "simple_qa",
    label: "1. Simple QA (Zero/LOW Think)",
    query: "Explain what an API is in one concise sentence.",
    alpha: 0.5,
    includeStatic: false,
    maxCost: "",
  },
  {
    id: "policy_rag",
    label: "2. Enterprise Policy RAG",
    query: "What is the transaction limit in Mumbai?",
    alpha: 0.5,
    includeStatic: true,
    maxCost: "",
  },
  {
    id: "sla_math",
    label: "3. SLA Math (Python Sandbox)",
    query: "Calculate 15% of 4200.",
    alpha: 0.5,
    includeStatic: false,
    maxCost: "",
  },
  {
    id: "cache_repeat",
    label: "4. Cache Repeat (<10ms, $0)",
    query: "What is the transaction limit in Mumbai?",
    alpha: 0.5,
    includeStatic: true,
    maxCost: "",
  },
  {
    id: "slot_swap",
    label: "5. Adversarial Slot Swap (Mumbai -> Delhi)",
    query: "What is the transaction limit in Delhi?",
    alpha: 0.5,
    includeStatic: true,
    maxCost: "",
  },
  {
    id: "high_risk",
    label: "6. High-Risk Compliance / Heavy Tier",
    query: "Analyze chargeback compliance thresholds and legal escalation above $25,000.",
    alpha: 0.1,
    includeStatic: true,
    maxCost: "",
  },
];

const VERDICT_BADGE = {
  PASS: "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]",
  ESCALATE: "border-[#fecaca] bg-[#fef2f2] text-[#b91c1c]",
  ABSTAIN: "border-[#fde68a] bg-[#fffbeb] text-[#b45309]",
};

export default function CompilerPlayground({ onExecuted, defaultSimulate }) {
  const [query, setQuery] = useState(PRESETS[1].query);
  const [alpha, setAlpha] = useState(0.5);
  const [maxCost, setMaxCost] = useState("");
  const [includeStatic, setIncludeStatic] = useState(true);
  const [simulate, setSimulate] = useState(defaultSimulate ?? true);
  const [includeHistory, setIncludeHistory] = useState(false);
  const [activePresetId, setActivePresetId] = useState("policy_rag");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  async function runExecution(override = null) {
    const q = override?.query ?? query;
    const a = override?.alpha ?? alpha;
    const st = override?.includeStatic ?? includeStatic;
    const mc = override?.maxCost !== undefined ? override.maxCost : maxCost;

    if (!q.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const payload = {
        query: q,
        alpha_cost_weight: Number(a),
        beta_latency_weight: 0.3,
        gamma_risk_weight: 0.2,
        include_static_context: Boolean(st),
        simulate: Boolean(simulate),
        max_cost_usd: mc !== "" && Number(mc) > 0 ? Number(mc) : null,
        conversation_history: includeHistory ? SAMPLE_MULTI_TURN_HISTORY : [],
        enable_context_compression: true,
        enable_budget_controller: true,
      };
      const data = await executeQuery(payload);
      setResult(data);
      if (onExecuted) onExecuted(data);
    } catch (err) {
      setError(err.message || "Execution failed");
    } finally {
      setLoading(false);
    }
  }

  function handlePreset(preset) {
    setActivePresetId(preset.id);
    setQuery(preset.query);
    setAlpha(preset.alpha);
    setIncludeStatic(preset.includeStatic);
    setMaxCost(preset.maxCost);
    runExecution(preset);
  }

  const tel = result?.telemetry;
  const isLocalCache = tel?.model_used === "semantic-micro-cache";
  const totalTok = tel
    ? tel.uncached_input_tokens +
      tel.cached_tokens +
      tel.visible_output_tokens +
      tel.thinking_tokens
    : 0;

  return (
    <div>
      {/* Pale Apple Gray Command Surface Band */}
      <section className="border-b border-[#d2d2d7] bg-[#f5f5f7]">
        <div className="mx-auto max-w-[1200px] space-y-5 px-5 py-6">
          <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5 space-y-5">
            <div className="flex flex-col gap-3 lg:flex-row">
              <div className="flex-1">
                <label className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Inference Request
                </label>
                <textarea
                  rows={2}
                  value={query}
                  onChange={(e) => {
                    setActivePresetId(null);
                    setQuery(e.target.value);
                  }}
                  placeholder="Enter a math calculation, policy lookup, compliance question, or adversarial swap..."
                  className="w-full rounded-xl border border-[#d2d2d7] bg-[#fafafa] px-3.5 py-2.5 text-sm text-[#1d1d1f] placeholder-[#86868b] focus:border-[#0071e3] focus:bg-white focus:outline-none"
                />
              </div>

              <div className="flex flex-col justify-end gap-2.5 lg:w-56">
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => runExecution()}
                  className="inline-flex items-center justify-center gap-2 rounded-full bg-[#0071e3] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[#0077ed] disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5 fill-current" strokeWidth={1.5} />
                  {loading ? "Compiling..." : "Compile & Execute"}
                </button>

                <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-[#6e6e73]">
                  <label className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={simulate}
                      onChange={(e) => setSimulate(e.target.checked)}
                      className="accent-[#0071e3]"
                    />
                    Simulate
                  </label>
                  <label className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={includeStatic}
                      onChange={(e) => setIncludeStatic(e.target.checked)}
                      className="accent-[#0071e3]"
                    />
                    Static Prefix
                  </label>
                  <label className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={includeHistory}
                      onChange={(e) => setIncludeHistory(e.target.checked)}
                      className="accent-[#0071e3]"
                    />
                    Multi-Turn History
                  </label>
                </div>
              </div>
            </div>

            {/* Policy Controls */}
            <div className="grid grid-cols-1 gap-5 border-t border-[#e5e5ea] pt-4 md:grid-cols-2">
              <div>
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="font-medium text-[#6e6e73]">
                    Frugal vs. Max-Accuracy (alpha_cost_weight)
                  </span>
                  <span className="rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#1d1d1f]">
                    alpha = {alpha.toFixed(2)} ·{" "}
                    {alpha <= 0.25
                      ? "Max-Accuracy"
                      : alpha >= 0.75
                      ? "Ultra-Frugal"
                      : "Balanced"}
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={alpha}
                  onChange={(e) => setAlpha(parseFloat(e.target.value))}
                  className="w-full accent-[#0071e3]"
                />
                <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[#6e6e73]">
                  <span>0.00 Max-Accuracy</span>
                  <span>0.50 Balanced</span>
                  <span>1.00 Ultra-Frugal</span>
                </div>
              </div>

              <div>
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="font-medium text-[#6e6e73]">
                    Hard Cost Cap (max_cost_usd, optional)
                  </span>
                  <button
                    type="button"
                    onClick={() => setMaxCost("0.0001")}
                    className="font-mono text-[11px] font-medium text-[#0071e3] hover:underline"
                  >
                    Set $0.0001 Cap
                  </button>
                </div>
                <div className="flex gap-2">
                  <input
                    type="number"
                    step="0.0001"
                    min="0"
                    value={maxCost}
                    onChange={(e) => setMaxCost(e.target.value)}
                    placeholder="Optional ceiling (e.g. 0.0001 or 0.02)"
                    className="w-full rounded-xl border border-[#d2d2d7] bg-[#fafafa] px-3 py-1.5 font-mono text-xs text-[#1d1d1f] placeholder-[#86868b] focus:border-[#0071e3] focus:bg-white focus:outline-none"
                  />
                  {maxCost && (
                    <button
                      type="button"
                      onClick={() => setMaxCost("")}
                      className="rounded-full border border-[#d2d2d7] bg-white px-3 text-xs font-medium text-[#6e6e73] hover:text-[#1d1d1f]"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Preset Chips */}
            <div className="border-t border-[#e5e5ea] pt-4">
              <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                Judge Demo Presets
              </div>
              <div className="flex flex-wrap gap-2">
                {PRESETS.map((p) => {
                  const active = activePresetId === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      disabled={loading}
                      onClick={() => handlePreset(p)}
                      className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition disabled:opacity-50 ${
                        active
                          ? "border-[#1d1d1f] bg-[#1d1d1f] text-white"
                          : "border-[#d2d2d7] bg-white text-[#1d1d1f] hover:border-[#1d1d1f] hover:bg-[#1d1d1f] hover:text-white"
                      }`}
                    >
                      {p.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Pure White Results Band */}
      <section className="bg-white">
        <div className="mx-auto max-w-[1200px] space-y-6 px-5 py-7">
          {error && (
            <div className="rounded-xl border border-[#fecaca] bg-[#fef2f2] p-3.5 font-mono text-xs text-[#b91c1c]">
              Error: {error}
            </div>
          )}

          {!result && !loading && (
            <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-10 text-center text-sm text-[#6e6e73]">
              Select any Judge Demo Preset above or submit a custom query to inspect the compiled{" "}
              <span className="font-mono text-[#1d1d1f]">ExecutionIR</span>, execution graph,
              cache-floor boundary math, and counterfactual replay.
            </div>
          )}

          {result && (
            <>
              {/* Adversarial Slot Verifier Alert */}
              {result.cache_lookup?.blocked_by_slot_verifier && (
                <div className="flex items-start gap-3 rounded-2xl border border-[#fde68a] bg-[#fffbeb] p-4 text-[#b45309]">
                  <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" strokeWidth={1.5} />
                  <div className="text-xs leading-relaxed">
                    <div className="font-semibold uppercase tracking-wider">
                      Blocked by Slot Verifier — Dangerous False Cache Hit Prevented
                    </div>
                    <div className="mt-1 font-mono text-[#92400e]">
                      Cosine similarity was{" "}
                      <strong>{result.cache_lookup.similarity_score.toFixed(4)}</strong> against{" "}
                      &quot;{result.cache_lookup.matched_query}&quot;, rejected due to{" "}
                      <strong>{result.cache_lookup.mismatch_reason}</strong>. Executed fresh
                      grounded pipeline instead.
                    </div>
                  </div>
                </div>
              )}

              {/* Apple Spec-Sheet Key Metric Strip */}
              <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    Compiled Task
                  </div>
                  <div className="mt-1.5 font-mono text-lg font-semibold tracking-tight text-[#1d1d1f]">
                    {result.ir.task_type}
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-[#6e6e73]">
                    Risk: {result.ir.risk_level}
                  </div>
                </div>

                <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    Measured Cost
                  </div>
                  <div className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#1d1d1f]">
                    ${tel.actual_cost_usd.toFixed(6)}
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-[#15803d]">
                    {result.counterfactual_replay.estimated_savings_vs_heavy_pct.toFixed(1)}% saved
                    vs. heavy
                  </div>
                </div>

                <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    End-to-End Latency
                  </div>
                  <div className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-[#1d1d1f]">
                    {result.total_latency_ms.toFixed(1)} ms
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-[#6e6e73]">
                    {isLocalCache ? "Local micro-cache" : "Compiled pipeline"}
                  </div>
                </div>

                <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    Confidence Verdict
                  </div>
                  <div className="mt-2 flex items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold ${
                        VERDICT_BADGE[result.confidence.verdict] || ""
                      }`}
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                      {result.confidence.verdict}
                    </span>
                    <span className="font-mono text-sm font-semibold text-[#1d1d1f]">
                      {result.confidence.overall_score.toFixed(2)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Interactive DAG Visualizer */}
              <DagVisualizer
                ir={result.ir}
                nodeTraces={result.node_traces}
                cacheLookup={result.cache_lookup}
              />

              {/* Adaptive Inference Budget Controller (VQ-IBC) */}
              <AdaptiveBudgetPanel
                budget={result.budget_allocation}
                compression={result.compression_report}
                verifiedMetrics={result.verified_quality_metrics}
                confidence={result.confidence}
                telemetry={tel}
              />

              {/* Output & Cache Boundary Split */}
              <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
                <div className="space-y-5">
                  <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                        Execution Output
                      </h3>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${
                          isLocalCache
                            ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
                            : "border-[#d2d2d7] bg-[#f5f5f7] text-[#6e6e73]"
                        }`}
                      >
                        {isLocalCache
                          ? "Local Cache Hit · $0 API Cost"
                          : `${tel.model_used} · ${tel.is_simulated ? "Simulated" : "Live API"}`}
                      </span>
                    </div>
                    <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-4 text-sm leading-relaxed text-[#1d1d1f]">
                      {result.final_answer}
                    </div>
                  </div>

                  {/* Token Attribution Stacked Bar */}
                  <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                    <div className="mb-3 flex items-center justify-between">
                      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                        Token Attribution
                      </h3>
                      <span className="font-mono text-xs text-[#6e6e73]">
                        {totalTok.toLocaleString()} total tokens
                      </span>
                    </div>

                    <div className="flex h-2 w-full overflow-hidden rounded-full bg-[#e5e5ea]">
                      {totalTok > 0 && (
                        <>
                          <div
                            title={`Uncached Input: ${tel.uncached_input_tokens}`}
                            className="bg-[#0071e3]"
                            style={{ width: `${(tel.uncached_input_tokens / totalTok) * 100}%` }}
                          />
                          <div
                            title={`Cached Input: ${tel.cached_tokens}`}
                            className="bg-[#15803d]"
                            style={{ width: `${(tel.cached_tokens / totalTok) * 100}%` }}
                          />
                          <div
                            title={`Visible Output: ${tel.visible_output_tokens}`}
                            className="bg-[#1d1d1f]"
                            style={{ width: `${(tel.visible_output_tokens / totalTok) * 100}%` }}
                          />
                          <div
                            title={`Hidden Thinking: ${tel.thinking_tokens}`}
                            className="bg-[#b45309]"
                            style={{ width: `${(tel.thinking_tokens / totalTok) * 100}%` }}
                          />
                        </>
                      )}
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-xs sm:grid-cols-4">
                      <div className="flex items-center gap-1.5 text-[#1d1d1f]">
                        <span className="h-2 w-2 rounded-full bg-[#0071e3]" />
                        Uncached: {tel.uncached_input_tokens}
                      </div>
                      <div className="flex items-center gap-1.5 text-[#15803d]">
                        <span className="h-2 w-2 rounded-full bg-[#15803d]" />
                        Cached: {tel.cached_tokens}
                      </div>
                      <div className="flex items-center gap-1.5 text-[#1d1d1f]">
                        <span className="h-2 w-2 rounded-full bg-[#1d1d1f]" />
                        Output: {tel.visible_output_tokens}
                      </div>
                      <div className="flex items-center gap-1.5 text-[#b45309]">
                        <span className="h-2 w-2 rounded-full bg-[#b45309]" />
                        Thinking: {tel.thinking_tokens}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-5">
                  <CacheBoundaryPanel telemetry={tel} />

                  {/* Evidence-Based Confidence Panel */}
                  <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                    <div className="mb-3 flex items-center justify-between">
                      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                        Evidence Confidence Signals
                      </h3>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold ${
                          VERDICT_BADGE[result.confidence.verdict] || ""
                        }`}
                      >
                        {result.confidence.verdict} ({result.confidence.overall_score.toFixed(2)})
                      </span>
                    </div>

                    <div className="space-y-2.5">
                      {Object.entries(result.confidence.signals).map(([key, val]) => (
                        <div key={key} className="font-mono text-xs">
                          <div className="mb-1 flex justify-between text-[#1d1d1f]">
                            <span>{key}</span>
                            <span className="text-[#6e6e73]">{(val * 100).toFixed(0)}%</span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#e5e5ea]">
                            <div
                              className={`h-full rounded-full ${
                                val >= 0.75
                                  ? "bg-[#15803d]"
                                  : val >= 0.45
                                  ? "bg-[#b45309]"
                                  : "bg-[#b91c1c]"
                              }`}
                              style={{ width: `${Math.round(val * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {result.confidence.failure_evidence?.length > 0 && (
                      <div className="mt-3 rounded-xl border border-[#fecaca] bg-[#fef2f2] p-3 font-mono text-xs text-[#b91c1c]">
                        <div className="font-semibold">Failure Evidence:</div>
                        <ul className="mt-1 list-disc pl-4">
                          {result.confidence.failure_evidence.map((ev, idx) => (
                            <li key={idx}>{ev}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Counterfactual Execution Replay Table */}
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                    Counterfactual Execution Replay
                  </h3>
                  <span className="font-mono text-xs font-medium text-[#15803d]">
                    Saved ${result.counterfactual_replay.estimated_savings_vs_heavy_usd.toFixed(6)}{" "}
                    ({result.counterfactual_replay.estimated_savings_vs_heavy_pct.toFixed(1)}%) vs
                    Heavy
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#d2d2d7] text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                      <tr>
                        <th className="py-2.5 pr-4">Status</th>
                        <th className="py-2.5 pr-4">Plan</th>
                        <th className="py-2.5 pr-4">Cost (USD)</th>
                        <th className="py-2.5 pr-4">Latency</th>
                        <th className="py-2.5">Compiler Rationale</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#e5e5ea]">
                      <tr className="bg-[#f5f5f7]">
                        <td className="py-3 pr-4">
                          <span className="rounded-full border border-[#bbf7d0] bg-[#f0fdf4] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#15803d]">
                            Actual ({result.counterfactual_replay.actual_execution.label})
                          </span>
                        </td>
                        <td className="py-3 pr-4 font-mono font-semibold text-[#1d1d1f]">
                          {result.counterfactual_replay.actual_execution.plan_id}
                        </td>
                        <td className="py-3 pr-4 font-mono font-semibold text-[#15803d]">
                          $
                          {result.counterfactual_replay.actual_execution.actual_cost_usd.toFixed(6)}
                        </td>
                        <td className="py-3 pr-4 font-mono text-[#1d1d1f]">
                          {result.counterfactual_replay.actual_execution.latency_ms.toFixed(1)} ms
                        </td>
                        <td className="py-3 text-[#1d1d1f]">
                          Models:{" "}
                          <span className="font-mono">
                            {result.counterfactual_replay.actual_execution.models_used.join(" -> ")}
                          </span>
                          {result.escalated ? " (escalated after verification)" : ""}
                        </td>
                      </tr>

                      {result.counterfactual_replay.alternatives.map((alt) => (
                        <tr key={alt.plan_id} className="bg-white">
                          <td className="py-3 pr-4">
                            <span className="rounded-full border border-[#d2d2d7] bg-white px-2.5 py-0.5 font-mono text-[10px] text-[#6e6e73]">
                              Counterfactual ({alt.label})
                            </span>
                          </td>
                          <td className="py-3 pr-4 font-mono text-[#1d1d1f]">
                            {alt.plan_id}
                            {!alt.feasible && (
                              <span className="ml-1.5 rounded-full border border-[#fecaca] bg-[#fef2f2] px-1.5 py-0.5 text-[10px] text-[#b91c1c]">
                                Infeasible
                              </span>
                            )}
                          </td>
                          <td className="py-3 pr-4 font-mono text-[#6e6e73]">
                            ${alt.estimated_cost_usd.toFixed(6)}
                          </td>
                          <td className="py-3 pr-4 font-mono text-[#6e6e73]">
                            {alt.estimated_latency_ms.toFixed(1)} ms
                          </td>
                          <td className="py-3 text-[#6e6e73]">{alt.compiler_explanation}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
