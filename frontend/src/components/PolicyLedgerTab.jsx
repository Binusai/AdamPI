import { useEffect, useState } from "react";
import { RotateCcw, RefreshCw } from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import { fetchPolicyState, fetchRecentTelemetry, resetPolicyAndCache } from "../api";

export default function PolicyLedgerTab() {
  const [policy, setPolicy] = useState(null);
  const [telemetry, setTelemetry] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function refreshAll() {
    setLoading(true);
    setError(null);
    try {
      const [pol, rec] = await Promise.all([
        fetchPolicyState(),
        fetchRecentTelemetry(25),
      ]);
      setPolicy(pol);
      setTelemetry(rec);
    } catch (err) {
      setError(err.message || "Failed to load policy state");
    } finally {
      setLoading(false);
    }
  }

  async function handleReset() {
    setLoading(true);
    setError(null);
    try {
      await resetPolicyAndCache();
      await refreshAll();
    } catch (err) {
      setError(err.message || "Failed to reset policy & cache");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  const armChartData = (policy?.arms || []).map((a) => ({
    arm: a.arm_id,
    pulls: a.pull_count,
    avgReward: Number(a.avg_reward.toFixed(3)),
  }));

  return (
    <div>
      {/* Pale Apple Gray Header + Cumulative Savings Band */}
      <section className="border-b border-[#d2d2d7] bg-[#f5f5f7]">
        <div className="mx-auto max-w-[1200px] space-y-6 px-5 py-7">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold tracking-[-0.025em] text-[#1d1d1f]">
                Online Policy (SafeLinUCB) &amp; Execution Ledger
              </h2>
              <p className="mt-1 text-sm text-[#6e6e73]">
                Informative-prior contextual bandit bounded by hard cost/latency constraints and
                zero exploration on high-risk queries.
              </p>
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                disabled={loading}
                onClick={refreshAll}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#d2d2d7] bg-white px-4 py-2 text-xs font-medium text-[#1d1d1f] transition hover:border-[#1d1d1f]"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                  strokeWidth={1.5}
                />
                Refresh
              </button>
              <button
                type="button"
                disabled={loading}
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#fecaca] bg-[#fef2f2] px-4 py-2 text-xs font-medium text-[#b91c1c] transition hover:bg-[#fee2e2]"
              >
                <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
                Reset Policy &amp; Cache
              </button>
            </div>
          </div>

          {error && (
            <div className="rounded-xl border border-[#fecaca] bg-[#fef2f2] p-3.5 font-mono text-xs text-[#b91c1c]">
              {error}
            </div>
          )}

          {policy && (
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4 font-mono">
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Total Executions Logged
                </div>
                <div className="mt-2 text-3xl font-semibold tracking-tight text-[#1d1d1f]">
                  {policy.total_executions}
                </div>
              </div>
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Cumulative Actual Spend
                </div>
                <div className="mt-2 text-2xl font-semibold tracking-tight text-[#1d1d1f]">
                  ${policy.cumulative_actual_cost_usd.toFixed(6)}
                </div>
              </div>
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <div className="font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Fixed Heavy Baseline Est.
                </div>
                <div className="mt-2 text-2xl font-semibold tracking-tight text-[#6e6e73]">
                  ${policy.cumulative_baseline_cost_usd.toFixed(6)}
                </div>
              </div>
              <div className="rounded-2xl border border-[#bbf7d0] bg-[#f0fdf4] p-5">
                <div className="font-sans text-[11px] font-medium uppercase tracking-wider text-[#15803d]">
                  Cumulative USD Saved
                </div>
                <div className="mt-2 text-2xl font-semibold tracking-tight text-[#15803d]">
                  ${policy.cumulative_savings_usd.toFixed(6)}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Pure White Charts & Ledger Band */}
      <section className="bg-white">
        <div className="mx-auto max-w-[1200px] space-y-6 px-5 py-7">
          {policy && (
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <h3 className="mb-3 text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                  SafeLinUCB Arm Pulls &amp; Average Reward
                </h3>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={armChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5ea" />
                      <XAxis dataKey="arm" stroke="#6e6e73" tick={{ fontSize: 11, fill: "#6e6e73" }} />
                      <YAxis stroke="#6e6e73" tick={{ fontSize: 11, fill: "#6e6e73" }} />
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
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar
                        dataKey="pulls"
                        name="Pull Count"
                        fill="#0071e3"
                        radius={[4, 4, 0, 0]}
                      />
                      <Bar
                        dataKey="avgReward"
                        name="Avg Reward"
                        fill="#1d1d1f"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
                <h3 className="mb-3 text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                  Learned Arm Parameters (theta weights)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead className="border-b border-[#d2d2d7] font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                      <tr>
                        <th className="py-2.5 pr-3">Arm</th>
                        <th className="py-2.5 pr-3">Pulls</th>
                        <th className="py-2.5 pr-3">Avg Reward</th>
                        <th className="py-2.5">Theta [len, math, doc, risk, alpha, beta]</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#e5e5ea] text-[#1d1d1f]">
                      {policy.arms.map((arm) => (
                        <tr key={arm.arm_id}>
                          <td className="py-3 pr-3 font-semibold">{arm.arm_id}</td>
                          <td className="py-3 pr-3">{arm.pull_count}</td>
                          <td className="py-3 pr-3 text-[#15803d]">
                            {arm.avg_reward.toFixed(4)}
                          </td>
                          <td className="py-3 text-[11px] text-[#6e6e73]">
                            [{arm.theta_weights.join(", ")}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* SQLite Telemetry Ledger */}
          <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
            <h3 className="mb-3 text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
              Recent SQLite Execution Records (Last 25)
            </h3>
            {!telemetry?.records?.length ? (
              <div className="py-8 text-center text-xs text-[#6e6e73]">
                No executions logged yet. Run presets in the Playground tab.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="border-b border-[#d2d2d7] font-sans text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                    <tr>
                      <th className="py-2.5 pr-4">Query</th>
                      <th className="py-2.5 pr-4">Plan</th>
                      <th className="py-2.5 pr-4">Flags</th>
                      <th className="py-2.5 pr-4">Tokens (C/T)</th>
                      <th className="py-2.5 pr-4">Actual Cost</th>
                      <th className="py-2.5 pr-4">Latency</th>
                      <th className="py-2.5">Reward</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e5e5ea] text-[#1d1d1f]">
                    {telemetry.records.map((rec) => (
                      <tr key={rec.request_id}>
                        <td className="max-w-xs truncate py-3 pr-4 font-sans text-[#1d1d1f]">
                          {rec.query}
                        </td>
                        <td className="py-3 pr-4 font-semibold">{rec.selected_plan}</td>
                        <td className="py-3 pr-4 space-x-1">
                          {rec.cache_hit && (
                            <span className="rounded-full border border-[#bfdbfe] bg-[#eff6ff] px-2 py-0.5 text-[10px] font-medium text-[#0071e3]">
                              CACHE
                            </span>
                          )}
                          {rec.slot_blocked && (
                            <span className="rounded-full border border-[#fde68a] bg-[#fffbeb] px-2 py-0.5 text-[10px] font-medium text-[#b45309]">
                              SLOT_BLK
                            </span>
                          )}
                          {rec.escalated && (
                            <span className="rounded-full border border-[#fecaca] bg-[#fef2f2] px-2 py-0.5 text-[10px] font-medium text-[#b91c1c]">
                              ESC
                            </span>
                          )}
                          {!rec.cache_hit && !rec.slot_blocked && !rec.escalated && (
                            <span className="text-[#6e6e73]">—</span>
                          )}
                        </td>
                        <td className="py-3 pr-4 text-[#6e6e73]">
                          {rec.cached_tokens}/{rec.thinking_tokens}
                        </td>
                        <td className="py-3 pr-4 text-[#15803d]">
                          ${rec.actual_cost_usd.toFixed(6)}
                        </td>
                        <td className="py-3 pr-4">{rec.latency_ms.toFixed(1)} ms</td>
                        <td className="py-3">{rec.reward.toFixed(3)}</td>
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
