import { useState } from "react";
import { CheckCircle2, XCircle, Terminal } from "lucide-react";
import { runLiveProbe } from "../api";

const MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-4-neon"];

export default function LiveProbeTab() {
  const [modelName, setModelName] = useState("gemini-2.5-flash");
  const [dryRun, setDryRun] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [probe, setProbe] = useState(null);

  async function handleRunProbe() {
    setLoading(true);
    setError(null);
    try {
      const data = await runLiveProbe({
        model_name: modelName,
        simulate: dryRun,
      });
      setProbe(data);
    } catch (err) {
      setError(err.message || "Probe execution failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      {/* Pale Apple Gray Header Band */}
      <section className="border-b border-[#d2d2d7] bg-[#f5f5f7]">
        <div className="mx-auto max-w-[1200px] px-5 py-7">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold tracking-[-0.025em] text-[#1d1d1f]">
                4-Call Live Gemini API Verification Probe
              </h2>
              <p className="mt-1 max-w-2xl text-sm text-[#6e6e73]">
                Capped around 10k–15k tokens total to protect quota while proving cold warmup,
                byte-identical cache hits, Token-0 cache busting, and thinking-token deltas.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="rounded-full border border-[#d2d2d7] bg-white px-4 py-2 font-mono text-xs text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
              >
                {MODELS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>

              <label className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[#d2d2d7] bg-white px-4 py-2 text-xs font-medium text-[#1d1d1f]">
                <input
                  type="checkbox"
                  checked={dryRun}
                  onChange={(e) => setDryRun(e.target.checked)}
                  className="accent-[#0071e3]"
                />
                Dry-Run Simulation
              </label>

              <button
                type="button"
                disabled={loading}
                onClick={handleRunProbe}
                className="inline-flex items-center gap-2 rounded-full bg-[#0071e3] px-5 py-2 text-xs font-medium text-white transition hover:bg-[#0077ed] disabled:opacity-50"
              >
                <Terminal className="h-3.5 w-3.5" strokeWidth={1.5} />
                {loading ? "Running 4-Call Proof..." : "Run 4-Call Live API Proof"}
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Pure White Results Band */}
      <section className="bg-white">
        <div className="mx-auto max-w-[1200px] space-y-5 px-5 py-7">
          {error && (
            <div className="rounded-xl border border-[#fecaca] bg-[#fef2f2] p-3.5 font-mono text-xs text-[#b91c1c]">
              {error}
            </div>
          )}

          {!probe && !loading && (
            <div className="rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-10 text-center text-sm text-[#6e6e73]">
              Select a Gemini model generation and click{" "}
              <strong>Run 4-Call Live API Proof</strong> to inspect raw{" "}
              <span className="font-mono text-[#1d1d1f]">usage_metadata</span> across Warmup,
              Cache Hit, Volatile Token-0 Bust, and Thinking Effort Delta.
            </div>
          )}

          {probe && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#d2d2d7] bg-[#f5f5f7] p-4 font-mono text-xs">
                <div className="flex flex-wrap items-center gap-3">
                  <span
                    className={`rounded-full border px-3 py-0.5 font-sans text-[11px] font-semibold ${
                      probe.is_simulated
                        ? "border-[#fde68a] bg-[#fffbeb] text-[#b45309]"
                        : "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
                    }`}
                  >
                    {probe.is_simulated ? "Offline Simulation" : "Live Gemini API Telemetry"}
                  </span>
                  <span className="text-[#1d1d1f]">
                    Total Tokens:{" "}
                    <strong>{probe.total_tokens_consumed.toLocaleString()}</strong>
                  </span>
                  <span className="text-[#15803d]">
                    Total Cost: <strong>${probe.total_cost_usd.toFixed(6)}</strong>
                  </span>
                </div>

                {probe.fallback_reason && (
                  <span className="font-sans text-[#b45309]">{probe.fallback_reason}</span>
                )}
              </div>

              {/* 3 Verification Checks */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
                {[
                  {
                    label: "Call 2 Cache Hit (cached_tokens > 0)",
                    ok: probe.cache_hit_verified_on_call_2,
                  },
                  {
                    label: "Call 3 Volatile Prefix Bust (cached_tokens == 0)",
                    ok: probe.cache_bust_verified_on_call_3,
                  },
                  {
                    label: "Call 4 HIGH > LOW Thinking Token Delta",
                    ok: probe.thinking_delta_verified_on_call_4,
                  },
                ].map((item) => (
                  <div
                    key={item.label}
                    className={`flex items-center gap-2 rounded-2xl border p-3.5 font-mono ${
                      item.ok
                        ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
                        : "border-[#fecaca] bg-[#fef2f2] text-[#b91c1c]"
                    }`}
                  >
                    {item.ok ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0" strokeWidth={1.5} />
                    ) : (
                      <XCircle className="h-4 w-4 shrink-0" strokeWidth={1.5} />
                    )}
                    <span>{item.label}</span>
                  </div>
                ))}
              </div>

              {/* 4-Card Proof Strip */}
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                {probe.steps.map((step) => {
                  const t = step.telemetry;
                  return (
                    <div
                      key={step.step_id}
                      className="rounded-2xl border border-[#d2d2d7] bg-white p-5 space-y-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                          {step.title}
                        </h3>
                        <span className="rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2.5 py-0.5 font-mono text-[11px] text-[#6e6e73]">
                          {t.model_used}
                        </span>
                      </div>
                      <p className="text-xs leading-relaxed text-[#6e6e73]">{step.purpose}</p>

                      <div className="grid grid-cols-3 gap-3 rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] p-3.5 font-mono text-xs">
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Prompt Tok</div>
                          <div className="mt-0.5 font-semibold text-[#1d1d1f]">
                            {t.prompt_tokens.toLocaleString()}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Cached Tok</div>
                          <div
                            className={`mt-0.5 font-semibold ${
                              t.cached_tokens > 0 ? "text-[#15803d]" : "text-[#b45309]"
                            }`}
                          >
                            {t.cached_tokens.toLocaleString()}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Thinking Tok</div>
                          <div className="mt-0.5 font-semibold text-[#1d1d1f]">
                            {t.thinking_tokens.toLocaleString()}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Visible Out</div>
                          <div className="mt-0.5 text-[#1d1d1f]">{t.visible_output_tokens}</div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Thinking Param</div>
                          <div className="mt-0.5 truncate text-[#1d1d1f]">
                            {JSON.stringify(t.thinking_param_sent)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase text-[#6e6e73]">Cost (USD)</div>
                          <div className="mt-0.5 font-semibold text-[#15803d]">
                            ${t.actual_cost_usd.toFixed(6)}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
