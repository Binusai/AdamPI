import { useEffect, useState } from "react";
import { ArrowLeft, RefreshCw, ShieldCheck } from "lucide-react";
import { fetchTokensSummary } from "../api";

function fmtUsd(val) {
  const num = Number(val || 0);
  if (num === 0) return "$0.000000";
  if (num < 0.01) return `$${num.toFixed(6)}`;
  return `$${num.toFixed(4)}`;
}

export default function TokensCostPage({ onBackToChat }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadSummary() {
    setLoading(true);
    setError("");
    try {
      const res = await fetchTokensSummary(100);
      setData(res);
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadSummary();
  }, []);

  const wallet = data?.wallet || {
    wallet_limit_tokens: 100000,
    total_tokens_used: 0,
    remaining_tokens: 100000,
    total_cost_usd: 0,
    neuroroute_tokens_used: 0,
    neuroroute_cost_usd: 0,
    raw_tokens_used: 0,
    raw_cost_usd: 0,
    total_requests: 0,
    security_redactions_total: 0,
  };

  const records = data?.recent_records || [];
  const usedPct = Math.min(
    100,
    wallet.wallet_limit_tokens > 0
      ? (wallet.total_tokens_used / wallet.wallet_limit_tokens) * 100
      : 0
  );

  return (
    <div className="mx-auto max-w-[1160px] px-4 py-7 sm:px-6">
      {/* Header Row */}
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBackToChat}
            className="inline-flex items-center gap-1.5 rounded-full border border-[#d2d2d7] bg-white px-3.5 py-1.5 text-[12.5px] font-medium text-[#1d1d1f] hover:bg-[#f5f5f7]"
          >
            <ArrowLeft className="h-3.5 w-3.5" strokeWidth={1.6} />
            Back to Chat
          </button>
          <div>
            <h1 className="text-[24px] font-semibold tracking-[-0.025em] text-[#1d1d1f]">
              API Token &amp; Cost Live Teller
            </h1>
            <p className="text-[13px] text-[#6e6e73]">
              Real-time wallet balance, cumulative USD spend, and per-prompt audit ledger
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={loadSummary}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-full border border-[#d2d2d7] bg-white px-3.5 py-1.5 text-[12.5px] font-medium text-[#1d1d1f] hover:bg-[#f5f5f7]"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            strokeWidth={1.6}
          />
          Refresh
        </button>
      </div>

      {error && (
        <div className="mb-5 rounded-2xl border border-[#fecaca] bg-[#fef2f2] px-4 py-3 text-[13px] text-[#991b1b]">
          {error}
        </div>
      )}

      {/* Primary KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[20px] border border-[#d2d2d7] bg-[#f5f5f7] p-5">
          <div className="text-[12px] font-medium text-[#6e6e73]">
            Current Cumulative Cost
          </div>
          <div className="mt-2 font-mono text-[28px] font-semibold tracking-tight text-[#1d1d1f]">
            {fmtUsd(wallet.total_cost_usd)}
          </div>
          <div className="mt-1 text-[11.5px] text-[#6e6e73]">
            Across {wallet.total_requests} logged prompt
            {wallet.total_requests === 1 ? "" : "s"}
          </div>
        </div>

        <div className="rounded-[20px] border border-[#d2d2d7] bg-[#f5f5f7] p-5">
          <div className="text-[12px] font-medium text-[#6e6e73]">
            Available Tokens Remaining
          </div>
          <div className="mt-2 font-mono text-[28px] font-semibold tracking-tight text-[#0071e3]">
            {wallet.remaining_tokens.toLocaleString()}
          </div>
          <div className="mt-1 font-mono text-[11.5px] text-[#6e6e73]">
            out of {wallet.wallet_limit_tokens.toLocaleString()} wallet limit
          </div>
        </div>

        <div className="rounded-[20px] border border-[#d2d2d7] bg-[#f5f5f7] p-5">
          <div className="text-[12px] font-medium text-[#6e6e73]">
            Total Tokens Used
          </div>
          <div className="mt-2 font-mono text-[28px] font-semibold tracking-tight text-[#1d1d1f]">
            {wallet.total_tokens_used.toLocaleString()}
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6e6e73]">
            AdamPI: {wallet.neuroroute_tokens_used.toLocaleString()} · Raw:{" "}
            {wallet.raw_tokens_used.toLocaleString()}
          </div>
        </div>

        <div className="rounded-[20px] border border-[#d2d2d7] bg-[#f5f5f7] p-5">
          <div className="text-[12px] font-medium text-[#6e6e73]">
            Security Shield Scrubs
          </div>
          <div className="mt-2 flex items-center gap-2 font-mono text-[28px] font-semibold tracking-tight text-[#15803d]">
            <ShieldCheck className="h-6 w-6 shrink-0" strokeWidth={1.6} />
            {wallet.security_redactions_total}
          </div>
          <div className="mt-1 text-[11.5px] text-[#6e6e73]">
            Keys, cards, SSNs &amp; emails stripped pre-call
          </div>
        </div>
      </div>

      {/* Wallet Quota Meter */}
      <div className="mt-5 rounded-[20px] border border-[#d2d2d7] bg-white p-5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[13px] font-semibold text-[#1d1d1f]">
            API Token Wallet Meter
          </span>
          <span className="font-mono text-[12px] text-[#6e6e73]">
            {wallet.total_tokens_used.toLocaleString()} used ·{" "}
            {wallet.remaining_tokens.toLocaleString()} remaining (
            {usedPct.toFixed(2)}%)
          </span>
        </div>
        <div className="h-3 w-full overflow-hidden rounded-full bg-[#f5f5f7]">
          <div
            className="h-full rounded-full bg-[#0071e3] transition-all duration-500"
            style={{ width: `${Math.max(usedPct > 0 ? 1 : 0, usedPct)}%` }}
          />
        </div>
        <div className="mt-3 flex flex-wrap gap-6 text-[12px] text-[#6e6e73]">
          <span>
            AdamPI Spend:{" "}
            <strong className="font-mono text-[#0071e3]">
              {fmtUsd(wallet.neuroroute_cost_usd)}
            </strong>{" "}
            ({wallet.neuroroute_tokens_used.toLocaleString()} tok)
          </span>
          <span>
            Raw Baseline Spend:{" "}
            <strong className="font-mono text-[#1d1d1f]">
              {fmtUsd(wallet.raw_cost_usd)}
            </strong>{" "}
            ({wallet.raw_tokens_used.toLocaleString()} tok)
          </span>
        </div>
      </div>

      {/* Prompt History Ledger */}
      <div className="mt-6 overflow-hidden rounded-[20px] border border-[#d2d2d7] bg-white">
        <div className="flex items-center justify-between border-b border-[#d2d2d7] bg-[#f5f5f7] px-5 py-3.5">
          <div>
            <h2 className="text-[14px] font-semibold text-[#1d1d1f]">
              Prompt Execution &amp; Cost History
            </h2>
            <p className="text-[11.5px] text-[#6e6e73]">
              Every prompt with mode, tokens consumed, USD cost, latency, and HMAC audit seal
            </p>
          </div>
          <span className="rounded-full border border-[#d2d2d7] bg-white px-2.5 py-0.5 font-mono text-[11px] text-[#6e6e73]">
            {records.length} entries
          </span>
        </div>

        {records.length === 0 ? (
          <div className="px-5 py-12 text-center text-[13px] text-[#6e6e73]">
            No prompts recorded yet. Send a message in Chat or Compare Side-by-Side to
            watch live tokens and costs appear here.
          </div>
        ) : (
          <div className="divide-y divide-[#e5e5ea]">
            {records.map((rec) => {
              const totalTok =
                (rec.prompt_tokens || 0) +
                (rec.visible_output_tokens || 0) +
                (rec.thinking_tokens || 0);
              const isRaw = rec.run_mode === "raw_baseline";
              return (
                <div
                  key={rec.request_id}
                  className="flex flex-col justify-between gap-3 px-5 py-4 transition-colors hover:bg-[#f5f5f7]/60 sm:flex-row sm:items-center"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[10.5px] font-medium ${
                          isRaw
                            ? "border border-[#d2d2d7] bg-[#f5f5f7] text-[#1d1d1f]"
                            : "bg-[#eff6ff] text-[#0071e3]"
                        }`}
                      >
                        {isRaw ? "Raw Baseline" : "AdamPI"}
                      </span>
                      <span className="font-mono text-[11px] text-[#6e6e73]">
                        {rec.chosen_plan_id}
                      </span>
                      {rec.cache_hit && (
                        <span className="rounded-full bg-[#f0fdf4] px-2 py-0.5 font-mono text-[10px] font-medium text-[#15803d]">
                          Cache Hit
                        </span>
                      )}
                      {rec.security_redactions > 0 && (
                        <span className="rounded-full bg-[#f0fdf4] px-2 py-0.5 font-mono text-[10px] text-[#15803d]">
                          {rec.security_redactions} PII Scrubbed
                        </span>
                      )}
                    </div>
                    <p className="mt-1 truncate text-[13.5px] font-medium text-[#1d1d1f]">
                      {rec.query_preview}
                    </p>
                    <div className="mt-0.5 flex flex-wrap items-center gap-3 font-mono text-[10.5px] text-[#6e6e73]">
                      <span>{rec.created_at}</span>
                      {rec.audit_hash && (
                        <span>HMAC: {rec.audit_hash.slice(0, 14)}...</span>
                      )}
                    </div>
                  </div>

                  <div className="flex w-full shrink-0 items-center justify-between gap-4 border-t border-[#f0f0f3] pt-2.5 sm:w-auto sm:border-t-0 sm:pt-0">
                    <div className="sm:text-right">
                      <div className="font-mono text-[13px] font-semibold text-[#1d1d1f]">
                        {totalTok.toLocaleString()} tok
                      </div>
                      <div className="font-mono text-[10.5px] text-[#6e6e73]">
                        {rec.prompt_tokens} in / {rec.visible_output_tokens} out
                        {rec.thinking_tokens > 0 ? ` / ${rec.thinking_tokens} think` : ""}
                      </div>
                    </div>

                    <div className="min-w-[96px] rounded-xl border border-[#d2d2d7] bg-[#f5f5f7] px-3 py-1.5 text-right">
                      <div className="font-mono text-[12.5px] font-semibold text-[#1d1d1f]">
                        {fmtUsd(rec.actual_cost_usd)}
                      </div>
                      <div className="font-mono text-[10px] text-[#6e6e73]">
                        {Math.round(rec.latency_ms)} ms
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
