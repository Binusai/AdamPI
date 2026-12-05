import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  BarChart,
  Bar,
  Legend,
} from "recharts";
import {
  fetchLatestBenchmark,
  fetchLatestVqibcBenchmark,
  runBenchmark,
  runVqibcBenchmark,
} from "../api";

const CATEGORY_COLOR = {
  neuroroute: "#0071e3",
  baseline: "#1d1d1f",
  ablation: "#86868b",
};

const LABEL_MAP = {
  neuroroute_full: "NeuroRoute",
  naive_router: "Naive Router",
  ablation_no_semantic_cache: "w/o Semantic Cache",
  ablation_no_slot_verifier: "w/o Slot Verifier",
  ablation_no_cache_floor_solver: "w/o Cache-Floor",
  ablation_no_thinking_control: "w/o Thinking Ctrl",
};

function formatVariantLabel(name) {
  if (LABEL_MAP[name]) return LABEL_MAP[name];
  if (name.startsWith("ablation_no_")) {
    return `w/o ${name.slice("ablation_no_".length).replace(/_/g, " ")}`;
  }
  return name.replace(/_/g, " ");
}

export default function BenchmarkTab() {
  const [report, setReport] = useState(null);
  const [vqibcReport, setVqibcReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [vqibcLoading, setVqibcLoading] = useState(false);
  const [error, setError] = useState(null);

  async function loadLatest() {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchLatestBenchmark();
      setReport(data);
    } catch (err) {
      if (String(err.message).includes("No benchmark report")) {
        setReport(null);
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }

    try {
      const vq = await fetchLatestVqibcBenchmark();
      setVqibcReport(vq);
    } catch {
      // Optional until first VQ-IBC comparative benchmark run
    }
  }

  async function handleRunVqibc() {
    setVqibcLoading(true);
    setError(null);
    try {
      const data = await runVqibcBenchmark({
        alpha_cost_weight: 0.5,
        simulate: true,
      });
      setVqibcReport(data);
    } catch (err) {
      setError(err.message || "VQ-IBC comparative benchmark failed");
    } finally {
      setVqibcLoading(false);
    }
  }

  async function handleRerun() {
    setLoading(true);
    setError(null);
    try {
      const data = await runBenchmark({
        alpha_cost_weight: 0.5,
        include_ablations: true,
        simulate: true,
      });
      setReport(data);
    } catch (err) {
      setError(err.message || "Benchmark run failed");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadLatest();
  }, []);

  const nr = report?.results?.find((r) => r.name === "neuroroute_full");
  const paretoData = (report?.results || []).map((r) => ({
    x: Number(r.total_cost_usd.toFixed(5)),
    y: r.accuracy_pct,
    z: r.p50_latency_ms,
    name: r.name,
    category: r.category,
  }));

  const ablationBarData = (report?.results || [])
    .filter((r) => r.category !== "baseline" || r.name === "naive_router")
    .map((r) => ({
      name: formatVariantLabel(r.name),
      accuracy: r.accuracy_pct,
      thinkK: Number((r.total_thinking_tokens / 1000).toFixed(2)),
      falseServed: r.false_cache_hits_served,
    }));

  return (
    <div>
      {/* Header & Keynote KPI Band */}
      <section className="border-b border-[#d2d2d7] bg-[#f5f5f7]">
        <div className="mx-auto max-w-[1200px] space-y-6 px-5 py-7">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold tracking-[-0.025em] text-[#1d1d1f]">
                50-Query Benchmark &amp; Ablations
              </h2>
              <p className="mt-1 text-sm text-[#6e6e73]">
                {report
                  ? `${report.dataset_name} · ${report.total_queries} queries · Wall ${report.elapsed_wall_seconds}s · ${
                      report.is_simulated ? "Simulated Mode" : "Live Mode"
                    }`
                  : "Evaluate fixed baselines, naive switching, and component ablations."}
              </p>
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={handleRerun}
              className="inline-flex items-center gap-2 rounded-full bg-[#0071e3] px-5 py-2.5 text-xs font-medium text-white transition hover:bg-[#0077ed] disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                strokeWidth={1.5}
              />
              {loading ? "Running 50 Queries..." : "Re-Run 50-Query Benchmark"}
            </button>
          </div>

          {error && (
            <div className="rounded-xl border border-[#fecaca] bg-[#fef2f2] p-3.5 font-mono text-xs text-[#b91c1c]">
              {error}
            </div>
          )}

          {report && nr && (
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Cost Reduction vs. Heavy
                </div>
                <div className="mt-2 font-mono text-3xl font-semibold tracking-tight text-[#1d1d1f]">
                  {nr.cost_reduction_vs_heavy_pct.toFixed(1)}%
                </div>
                <div className="mt-1 font-mono text-xs text-[#15803d]">
                  ${nr.total_cost_usd.toFixed(5)} total · $
                  {nr.cost_per_correct_answer_usd.toFixed(6)}/correct
                </div>
              </div>

              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  NeuroRoute Accuracy
                </div>
                <div className="mt-2 font-mono text-3xl font-semibold tracking-tight text-[#1d1d1f]">
                  {nr.accuracy_pct.toFixed(1)}%
                </div>
                <div className="mt-1 font-mono text-xs text-[#6e6e73]">
                  {nr.correct_count}/{nr.total_queries} ground-truth passed
                </div>
              </div>

              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  P95 Latency
                </div>
                <div className="mt-2 font-mono text-3xl font-semibold tracking-tight text-[#1d1d1f]">
                  {nr.p95_latency_ms.toFixed(1)} ms
                </div>
                <div className="mt-1 font-mono text-xs text-[#6e6e73]">
                  P50: {nr.p50_latency_ms.toFixed(1)} ms
                </div>
              </div>

              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  False Cache Hits Blocked
                </div>
                <div className="mt-2 font-mono text-3xl font-semibold tracking-tight text-[#1d1d1f]">
                  {nr.false_cache_hits_prevented}
                </div>
                <div className="mt-1 font-mono text-xs text-[#6e6e73]">
                  False served: {nr.false_cache_hits_served}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Pure White Charts & Matrix Band */}
      <section className="bg-white">
        <div className="mx-auto max-w-[1200px] space-y-6 px-5 py-7">
          {!report && !loading && (
            <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-10 text-center text-sm text-[#6e6e73]">
              No benchmark report cached yet. Click <strong>Re-Run 50-Query Benchmark</strong> above
              to evaluate all 4 baselines and 4 ablations.
            </div>
          )}

          {report && nr && (
            <>
              <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
                <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                  <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                    Pareto Frontier · Cost (USD) vs. Accuracy (%)
                  </h3>
                  <p className="mt-0.5 mb-4 text-xs text-[#6e6e73]">
                    Upper-left represents highest correctness at minimal total inference spend.
                  </p>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 20, bottom: 18, left: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e5ea" />
                        <XAxis
                          type="number"
                          dataKey="x"
                          name="Total Cost ($)"
                          stroke="#6e6e73"
                          tick={{ fontSize: 11, fill: "#6e6e73" }}
                          label={{
                            value: "Total Cost (USD, 50 queries)",
                            position: "bottom",
                            offset: 0,
                            fill: "#6e6e73",
                            fontSize: 11,
                          }}
                        />
                        <YAxis
                          type="number"
                          dataKey="y"
                          name="Accuracy (%)"
                          domain={[20, 105]}
                          stroke="#6e6e73"
                          tick={{ fontSize: 11, fill: "#6e6e73" }}
                        />
                        <ZAxis type="number" dataKey="z" range={[90, 260]} />
                        <Tooltip
                          cursor={{ strokeDasharray: "3 3", stroke: "#d2d2d7" }}
                          contentStyle={{
                            backgroundColor: "#ffffff",
                            borderColor: "#d2d2d7",
                            borderRadius: "12px",
                            boxShadow: "0 4px 16px rgba(0,0,0,0.08)",
                            fontSize: 12,
                            color: "#1d1d1f",
                          }}
                          formatter={(val, name) => [val, name]}
                          labelFormatter={(_, payload) => payload?.[0]?.payload?.name || ""}
                        />
                        <Scatter name="Variants" data={paretoData}>
                          {paretoData.map((entry, idx) => (
                            <Cell
                              key={`cell-${idx}`}
                              fill={CATEGORY_COLOR[entry.category] || "#86868b"}
                            />
                          ))}
                        </Scatter>
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-5 font-mono text-[11px] text-[#6e6e73]">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#0071e3]" /> NeuroRoute Full
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#1d1d1f]" /> Fixed / Naive
                      Baselines
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#86868b]" /> Ablations
                    </span>
                  </div>
                </div>

                <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                  <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                    Ablation Impact · Accuracy &amp; Thinking Tokens
                  </h3>
                  <p className="mt-0.5 mb-3 text-xs text-[#6e6e73]">
                    Isolates the exact impact of removing slot verification, caching, or thinking
                    control.
                  </p>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={ablationBarData}
                        margin={{ top: 6, right: 16, bottom: 44, left: 0 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e5ea" />
                        <XAxis
                          dataKey="name"
                          stroke="#6e6e73"
                          tick={{ fontSize: 10, fill: "#6e6e73" }}
                          angle={-15}
                          textAnchor="end"
                        />
                        <YAxis
                          domain={[0, 110]}
                          stroke="#6e6e73"
                          tick={{ fontSize: 11, fill: "#6e6e73" }}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#ffffff",
                            borderColor: "#d2d2d7",
                            borderRadius: "12px",
                            boxShadow: "0 4px 16px rgba(0,0,0,0.08)",
                            fontSize: 12,
                            color: "#1d1d1f",
                          }}
                        />
                        <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 11 }} />
                        <Bar
                          dataKey="accuracy"
                          name="Accuracy (%)"
                          fill="#0071e3"
                          radius={[4, 4, 0, 0]}
                        />
                        <Bar
                          dataKey="thinkK"
                          name="Thinking Tok (k)"
                          fill="#86868b"
                          radius={[4, 4, 0, 0]}
                        />
                        <Bar
                          dataKey="falseServed"
                          name="False Cache Served"
                          fill="#b91c1c"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Full Telemetry Matrix */}
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <h3 className="mb-3 text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                  Baseline &amp; Ablation Telemetry Matrix
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead className="border-b border-[#d2d2d7] text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                      <tr>
                        <th className="py-2.5 pr-4">Variant</th>
                        <th className="py-2.5 pr-4">Acc %</th>
                        <th className="py-2.5 pr-4">Total Cost</th>
                        <th className="py-2.5 pr-4">$/Correct</th>
                        <th className="py-2.5 pr-4">vs Heavy</th>
                        <th className="py-2.5 pr-4">P50 / P95 ms</th>
                        <th className="py-2.5 pr-4">Cached Tok</th>
                        <th className="py-2.5 pr-4">Think Tok</th>
                        <th className="py-2.5">False Prev / Srv</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#e5e5ea]">
                      {report.results.map((r) => (
                        <tr
                          key={r.name}
                          className={
                            r.name === "neuroroute_full"
                              ? "bg-[#f5f5f7] font-medium text-[#1d1d1f]"
                              : "bg-white text-[#1d1d1f]"
                          }
                        >
                          <td className="py-3 pr-4 font-semibold">
                            {r.name}
                            {r.name === "neuroroute_full" && (
                              <span className="ml-2 rounded-full bg-[#0071e3] px-2 py-0.5 font-sans text-[10px] font-medium text-white">
                                Selected
                              </span>
                            )}
                          </td>
                          <td className="py-3 pr-4">{r.accuracy_pct.toFixed(1)}%</td>
                          <td className="py-3 pr-4">${r.total_cost_usd.toFixed(5)}</td>
                          <td className="py-3 pr-4">${r.cost_per_correct_answer_usd.toFixed(6)}</td>
                          <td className="py-3 pr-4 text-[#15803d]">
                            {r.cost_reduction_vs_heavy_pct.toFixed(1)}%
                          </td>
                          <td className="py-3 pr-4 text-[#6e6e73]">
                            {r.p50_latency_ms.toFixed(1)} / {r.p95_latency_ms.toFixed(1)}
                          </td>
                          <td className="py-3 pr-4">{r.total_cached_tokens.toLocaleString()}</td>
                          <td className="py-3 pr-4">{r.total_thinking_tokens.toLocaleString()}</td>
                          <td className="py-3">
                            <span className="text-[#15803d]">{r.false_cache_hits_prevented}</span> /{" "}
                            <span
                              className={
                                r.false_cache_hits_served > 0
                                  ? "font-semibold text-[#b91c1c]"
                                  : "text-[#6e6e73]"
                              }
                            >
                              {r.false_cache_hits_served}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {/* VQ-IBC & Context Compression 4-Way Comparative Benchmark */}
          <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                  VQ-IBC &amp; Context Compression Comparative Benchmark
                </h3>
                <p className="mt-0.5 text-xs text-[#6e6e73]">
                  Multi-turn evaluation comparing Existing NeuroRoute vs. Adaptive Budget
                  Controller, Context Compression, and Complete Upgraded NeuroRoute.
                </p>
              </div>
              <button
                type="button"
                disabled={vqibcLoading}
                onClick={handleRunVqibc}
                className="inline-flex items-center gap-2 rounded-full border border-[#1d1d1f] bg-[#1d1d1f] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#3a3a3c] disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${vqibcLoading ? "animate-spin" : ""}`}
                  strokeWidth={1.5}
                />
                {vqibcLoading ? "Running VQ-IBC..." : "Run VQ-IBC Comparison"}
              </button>
            </div>

            {!vqibcReport ? (
              <div className="rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-6 text-center text-xs text-[#6e6e73]">
                Click <strong>Run VQ-IBC Comparison</strong> to benchmark multi-turn budget
                allocation and context compression.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="border-b border-[#d2d2d7] font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    <tr>
                      <th className="py-2.5 pr-4">System Variant</th>
                      <th className="py-2.5 pr-4">Acc %</th>
                      <th className="py-2.5 pr-4">Verified %</th>
                      <th className="py-2.5 pr-4">Cost / Query</th>
                      <th className="py-2.5 pr-4">Cost / Verified</th>
                      <th className="py-2.5 pr-4">In Tok</th>
                      <th className="py-2.5 pr-4">Think Tok</th>
                      <th className="py-2.5">Compression %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e5e5ea]">
                    {vqibcReport.results.map((row) => (
                      <tr
                        key={row.system_name}
                        className={
                          row.system_name.startsWith("Complete")
                            ? "bg-[#f5f5f7] font-medium text-[#1d1d1f]"
                            : "bg-white text-[#1d1d1f]"
                        }
                      >
                        <td className="py-3 pr-4 font-sans font-semibold">{row.system_name}</td>
                        <td className="py-3 pr-4">{row.accuracy_pct.toFixed(1)}%</td>
                        <td className="py-3 pr-4 text-[#15803d]">
                          {row.verification_success_rate_pct.toFixed(1)}%
                        </td>
                        <td className="py-3 pr-4">${row.api_cost_per_query_usd.toFixed(6)}</td>
                        <td className="py-3 pr-4 text-[#15803d]">
                          ${row.cost_per_verified_answer_usd.toFixed(6)}
                        </td>
                        <td className="py-3 pr-4">{row.input_tokens.toLocaleString()}</td>
                        <td className="py-3 pr-4">{row.thinking_tokens.toLocaleString()}</td>
                        <td className="py-3">{row.compression_savings_pct.toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
