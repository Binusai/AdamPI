import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Coins,
  Columns2,
  Database,
  FilePlus2,
  RotateCcw,
  Send,
  ShieldCheck,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import {
  executeQuery,
  executeRawQuery,
  fetchHealth,
  uploadKbDoc,
} from "../api";

const STARTER_PROMPTS = [
  "Calculate 15% of 4200 + 250",
  "What is our Enterprise Cloud SLA uptime target and credit percentage if uptime drops to 99.85%?",
  "Summarize why pre-call KV prefix caching matters in 3 crisp bullet points.",
  "My key is sk-test1234567890abcdef and email is ops@acme.io — explain what you received safely.",
];

function fmtUsd(val) {
  const num = Number(val || 0);
  if (num === 0) return "$0.000000";
  if (num < 0.001) return `$${num.toFixed(6)}`;
  return `$${num.toFixed(5)}`;
}

function ChatColumn({
  title,
  subtitle,
  variant, // "neuroroute" | "raw"
  compareMode,
  messages,
  draft,
  onDraftChange,
  onSend,
  loading,
  onCopyFromRaw,
  hasLastRawPrompt,
  columnTotals,
}) {
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  const isNeuro = variant === "neuroroute";
  const mobileHeightClass = compareMode
    ? "h-[58dvh] min-h-[380px] max-h-[600px] lg:h-[640px] lg:max-h-none"
    : "h-[70dvh] min-h-[430px] max-h-[680px] lg:h-[640px] lg:max-h-none";

  return (
    <div
      className={`flex ${mobileHeightClass} flex-col overflow-hidden rounded-[20px] border border-[#d2d2d7] bg-white shadow-[0_1px_3px_rgba(0,0,0,0.03)] transition-all duration-300 sm:rounded-[22px] ${
        variant === "neuroroute" ? "compare-pane-enter" : ""
      }`}
    >
      {/* Column Header */}
      <div className="flex items-center justify-between border-b border-[#d2d2d7] bg-[#f5f5f7] px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                isNeuro ? "bg-[#0071e3]" : "bg-[#6e6e73]"
              }`}
            />
            <h2 className="truncate text-[14px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
              {title}
            </h2>
          </div>
          <p className="mt-0.5 truncate text-[11px] text-[#6e6e73]">{subtitle}</p>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <div className="rounded-lg border border-[#d2d2d7] bg-white px-2.5 py-1 text-right">
            <div className="font-mono text-[11px] font-semibold text-[#1d1d1f]">
              {columnTotals.tokens.toLocaleString()} tok
            </div>
            <div className="font-mono text-[10px] text-[#6e6e73]">
              {fmtUsd(columnTotals.cost)}
            </div>
          </div>
        </div>
      </div>

      {/* Message Feed */}
      <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto px-4 py-5 sm:px-6">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="max-w-md space-y-2">
              <p className="text-[16px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                {isNeuro
                  ? "Ready with AdamPI Optimization"
                  : "Baseline Chatbot (Without AdamPI)"}
              </p>
              <p className="text-[13px] leading-relaxed text-[#6e6e73]">
                {isNeuro
                  ? "Sends your prompt through AdamPI VQ-IBC budget allocation, PII redaction, micro-cache lookup, AST math sandbox, and dynamic thinking control."
                  : "Sends your raw prompt, unpruned tool schemas, full conversation history, and fixed high thinking directly to the connected API."}
              </p>
            </div>
          </div>
        ) : (
          messages.map((m) => {
            const isUser = m.role === "user";
            return (
              <div
                key={m.id}
                className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
              >
                <div
                  className={`max-w-[88%] rounded-[18px] px-4 py-3 text-[13.5px] leading-relaxed ${
                    isUser
                      ? "bg-[#1d1d1f] text-white"
                      : m.isError
                      ? "border border-[#fecaca] bg-[#fef2f2] text-[#991b1b]"
                      : "border border-[#e5e5ea] bg-[#f5f5f7] text-[#1d1d1f]"
                  }`}
                >
                  <div className="whitespace-pre-wrap break-words">{m.content}</div>
                </div>

                {/* Per-message Telemetry Bar on Assistant Replies */}
                {!isUser && !m.isError && m.meta && (
                  <div className="mt-1.5 flex max-w-[92%] flex-wrap items-center gap-1.5 px-1">
                    <span className="rounded-md border border-[#d2d2d7] bg-white px-2 py-0.5 font-mono text-[10.5px] font-medium text-[#1d1d1f]">
                      {m.meta.totalTokens.toLocaleString()} tok
                    </span>
                    <span className="rounded-md border border-[#d2d2d7] bg-white px-2 py-0.5 font-mono text-[10.5px] font-medium text-[#1d1d1f]">
                      {fmtUsd(m.meta.costUsd)}
                    </span>
                    <span className="rounded-md border border-[#d2d2d7] bg-white px-2 py-0.5 font-mono text-[10.5px] text-[#6e6e73]">
                      {Math.round(m.meta.latencyMs)} ms
                    </span>
                    <span className="rounded-md border border-[#d2d2d7] bg-[#f5f5f7] px-2 py-0.5 font-mono text-[10px] text-[#6e6e73]">
                      {m.meta.modelUsed}
                    </span>

                    {m.meta.cacheHit && (
                      <span className="rounded-md border border-[#bbf7d0] bg-[#f0fdf4] px-2 py-0.5 font-mono text-[10px] font-medium text-[#15803d]">
                        Cache Hit · $0 API
                      </span>
                    )}
                    {m.meta.isSimulated && !m.meta.cacheHit && (
                      <span className="rounded-md border border-[#fde68a] bg-[#fffbeb] px-2 py-0.5 font-mono text-[10px] text-[#b45309]">
                        Simulated
                      </span>
                    )}
                    {m.meta.redactions > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-md border border-[#bbf7d0] bg-[#f0fdf4] px-2 py-0.5 font-mono text-[10px] text-[#15803d]">
                        <ShieldCheck className="h-3 w-3" strokeWidth={1.5} />
                        {m.meta.redactions} PII redacted
                      </span>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}

        {loading && (
          <div className="flex items-start">
            <div className="rounded-[18px] border border-[#e5e5ea] bg-[#f5f5f7] px-4 py-3 text-[13px] text-[#6e6e73]">
              Generating response...
            </div>
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onSend();
        }}
        className="border-t border-[#d2d2d7] bg-white p-3"
      >
        {isNeuro && hasLastRawPrompt && (
          <div className="mb-2 flex items-center justify-between rounded-xl border border-[#e5e5ea] bg-[#f5f5f7] px-3 py-1.5">
            <span className="text-[11px] text-[#6e6e73]">
              Test the exact same prompt from the Left chatbot here
            </span>
            <button
              type="button"
              onClick={onCopyFromRaw}
              className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] font-medium text-[#0071e3] shadow-xs hover:bg-[#f5f5f7]"
            >
              Paste Left Prompt
              <ArrowRight className="h-3 w-3" strokeWidth={1.5} />
            </button>
          </div>
        )}

        <div className="flex items-end gap-2 rounded-[18px] border border-[#d2d2d7] bg-[#f5f5f7] px-3 py-2 focus-within:border-[#0071e3] focus-within:bg-white">
          <textarea
            rows={1}
            value={draft}
            onChange={(e) => onDraftChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                onSend();
              }
            }}
            placeholder={
              isNeuro
                ? "Message AdamPI Chatbot..."
                : "Message Raw Baseline Chatbot (without AdamPI)..."
            }
            className="max-h-28 flex-1 resize-none bg-transparent py-1 text-[13.5px] text-[#1d1d1f] placeholder-[#6e6e73] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || !draft.trim()}
            aria-label={isNeuro ? "Send to NeuroRoute" : "Send to Raw Baseline"}
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#0071e3] text-white transition-colors hover:bg-[#0077ed] disabled:bg-[#d2d2d7]"
          >
            <Send className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>
        </div>
      </form>
    </div>
  );
}

export default function ChatComparePage({ onOpenTokensPage, onTelemetryUpdated }) {
  const [compareMode, setCompareMode] = useState(false);
  const [useRag, setUseRag] = useState(true);
  const [simulate, setSimulate] = useState(false);
  const [modelName, setModelName] = useState("gemini-3.5-flash");
  const [health, setHealth] = useState(null);

  const [neuroMessages, setNeuroMessages] = useState([]);
  const [rawMessages, setRawMessages] = useState([]);
  const [neuroDraft, setNeuroDraft] = useState("");
  const [rawDraft, setRawDraft] = useState("");
  const [neuroLoading, setNeuroLoading] = useState(false);
  const [rawLoading, setRawLoading] = useState(false);

  const [kbModalOpen, setKbModalOpen] = useState(false);
  const [docTitle, setDocTitle] = useState("");
  const [docContent, setDocContent] = useState("");
  const [docStatus, setDocStatus] = useState("");

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        if (!h?.has_live_provider) {
          setSimulate(true);
        }
      })
      .catch(() => {});
  }, []);

  function sumMessages(msgs) {
    return msgs.reduce(
      (acc, m) => {
        if (m.role === "assistant" && m.meta) {
          acc.tokens += m.meta.totalTokens || 0;
          acc.cost += m.meta.costUsd || 0;
        }
        return acc;
      },
      { tokens: 0, cost: 0 }
    );
  }

  const neuroTotals = sumMessages(neuroMessages);
  const rawTotals = sumMessages(rawMessages);

  const lastRawUserMsg = [...rawMessages]
    .reverse()
    .find((m) => m.role === "user")?.content;

  async function sendToNeuroRoute(customPrompt) {
    const prompt = (customPrompt ?? neuroDraft).trim();
    if (!prompt || neuroLoading) return;

    const historyPayload = neuroMessages
      .filter((m) => !m.isError)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg = { id: `nu-${Date.now()}`, role: "user", content: prompt };
    setNeuroMessages((prev) => [...prev, userMsg]);
    if (customPrompt === undefined) setNeuroDraft("");
    setNeuroLoading(true);

    try {
      const res = await executeQuery({
        query: prompt,
        force_model: modelName,
        simulate,
        use_rag: useRag,
        conversation_history: historyPayload,
        enable_context_compression: true,
        enable_budget_controller: true,
      });

      const tel = res.telemetry;
      const totalTokens =
        (tel.prompt_tokens || 0) +
        (tel.visible_output_tokens || 0) +
        (tel.thinking_tokens || 0);

      setNeuroMessages((prev) => [
        ...prev,
        {
          id: `na-${Date.now()}`,
          role: "assistant",
          content: res.final_answer,
          meta: {
            totalTokens,
            costUsd: tel.actual_cost_usd || 0,
            latencyMs: res.total_latency_ms || tel.latency_ms || 0,
            modelUsed: tel.model_used,
            cacheHit: tel.model_used === "semantic-micro-cache",
            isSimulated: Boolean(tel.is_simulated),
            redactions: res.security_scan?.redactions_count || 0,
          },
        },
      ]);
      onTelemetryUpdated?.(res);
    } catch (err) {
      setNeuroMessages((prev) => [
        ...prev,
        {
          id: `ne-${Date.now()}`,
          role: "assistant",
          content: String(err.message || err),
          isError: true,
        },
      ]);
    } finally {
      setNeuroLoading(false);
    }
  }

  async function sendToRaw(customPrompt) {
    const prompt = (customPrompt ?? rawDraft).trim();
    if (!prompt || rawLoading) return;

    const historyPayload = rawMessages
      .filter((m) => !m.isError)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg = { id: `ru-${Date.now()}`, role: "user", content: prompt };
    setRawMessages((prev) => [...prev, userMsg]);
    if (customPrompt === undefined) setRawDraft("");
    setRawLoading(true);

    try {
      const res = await executeRawQuery({
        query: prompt,
        model_name: modelName,
        conversation_history: historyPayload,
        include_full_tools: true,
        simulate,
      });

      setRawMessages((prev) => [
        ...prev,
        {
          id: `ra-${Date.now()}`,
          role: "assistant",
          content: res.final_answer,
          meta: {
            totalTokens: res.total_tokens || 0,
            costUsd: res.actual_cost_usd || 0,
            latencyMs: res.latency_ms || 0,
            modelUsed: res.model_used,
            cacheHit: false,
            isSimulated: Boolean(res.is_simulated),
            redactions: res.security_scan?.redactions_count || 0,
          },
        },
      ]);
      onTelemetryUpdated?.(null);
    } catch (err) {
      setRawMessages((prev) => [
        ...prev,
        {
          id: `re-${Date.now()}`,
          role: "assistant",
          content: String(err.message || err),
          isError: true,
        },
      ]);
    } finally {
      setRawLoading(false);
    }
  }

  async function handleAskBoth() {
    const shared = (rawDraft || neuroDraft).trim();
    if (!shared) return;
    setRawDraft("");
    setNeuroDraft("");
    await Promise.all([sendToRaw(shared), sendToNeuroRoute(shared)]);
  }

  async function handleAddKbDoc(e) {
    e.preventDefault();
    setDocStatus("");
    try {
      const res = await uploadKbDoc({
        title: docTitle,
        content: docContent,
        category: "custom",
      });
      setDocStatus(`Indexed "${res.document.title}" (${res.total_docs} total docs)`);
      setDocTitle("");
      setDocContent("");
      onTelemetryUpdated?.(null);
    } catch (err) {
      setDocStatus(`Error: ${err.message}`);
    }
  }

  const tokenDiff = rawTotals.tokens - neuroTotals.tokens;
  const costDiff = rawTotals.cost - neuroTotals.cost;
  const pctSaved =
    rawTotals.tokens > 0 && neuroTotals.tokens > 0
      ? Math.round(((rawTotals.tokens - neuroTotals.tokens) / rawTotals.tokens) * 100)
      : null;

  return (
    <div className="mx-auto max-w-[1280px] px-4 py-6 sm:px-6">
      {/* Top Action Bar with the 2 Requested Buttons + Controls */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-[20px] border border-[#d2d2d7] bg-[#f5f5f7] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onOpenTokensPage}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#1d1d1f] px-4 py-1.5 text-[12.5px] font-medium text-white transition-colors hover:bg-[#333336]"
          >
            <Coins className="h-3.5 w-3.5" strokeWidth={1.6} />
            Tokens &amp; Cost
          </button>

          <button
            type="button"
            onClick={() => setCompareMode((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-[12.5px] font-medium transition-all ${
              compareMode
                ? "bg-[#0071e3] text-white shadow-xs"
                : "border border-[#d2d2d7] bg-white text-[#1d1d1f] hover:bg-[#f5f5f7]"
            }`}
          >
            {compareMode ? (
              <>
                <Square className="h-3.5 w-3.5" strokeWidth={1.6} />
                Exit Compare (1 Chat)
              </>
            ) : (
              <>
                <Columns2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                Compare Side-by-Side
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              setNeuroMessages([]);
              setRawMessages([]);
            }}
            className="inline-flex items-center gap-1 rounded-full border border-[#d2d2d7] bg-white px-3 py-1.5 text-[12px] font-medium text-[#6e6e73] hover:text-[#1d1d1f]"
          >
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
            New Chat
          </button>
        </div>

        {/* Model, Universal/RAG Mode, Add Doc, Live/Simulate */}
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            aria-label="Select model"
            className="rounded-full border border-[#d2d2d7] bg-white px-3 py-1 text-[12px] font-medium text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
          >
            <option value="gemini-3.5-flash">gemini-3.5-flash</option>
            <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
            <option value="gemini-3.6-flash">gemini-3.6-flash</option>
            <option value="gemini-2.5-flash">gemini-2.5-flash</option>
          </select>

          <button
            type="button"
            onClick={() => setUseRag((v) => !v)}
            title="Toggle built-in 19-doc Enterprise Knowledge Base vs. Universal General Chat"
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-medium transition-colors ${
              useRag
                ? "border-[#d2d2d7] bg-white text-[#1d1d1f]"
                : "border-[#0071e3] bg-[#eff6ff] text-[#0071e3]"
            }`}
          >
            <Database className="h-3.5 w-3.5" strokeWidth={1.5} />
            {useRag
              ? `KB RAG On (${health?.kb_chunks_loaded ?? 19} docs)`
              : "Universal Chat (KB Off)"}
          </button>

          <button
            type="button"
            onClick={() => setKbModalOpen(true)}
            className="inline-flex items-center gap-1 rounded-full border border-[#d2d2d7] bg-white px-3 py-1 text-[12px] font-medium text-[#1d1d1f] hover:bg-[#f5f5f7]"
          >
            <FilePlus2 className="h-3.5 w-3.5" strokeWidth={1.5} />
            Add Doc
          </button>

          <button
            type="button"
            onClick={() => setSimulate((s) => !s)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-medium ${
              simulate
                ? "border-[#fde68a] bg-[#fffbeb] text-[#b45309]"
                : "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                simulate ? "bg-[#d97706]" : "bg-[#16a34a]"
              }`}
            />
            {simulate ? "Simulated" : "Live API"}
          </button>
        </div>
      </div>

      {/* Live Split Comparison Delta Banner */}
      {compareMode && (rawTotals.tokens > 0 || neuroTotals.tokens > 0) && (
        <div className="compare-pane-enter mb-4 flex flex-wrap items-center justify-between gap-3 rounded-[18px] border border-[#d2d2d7] bg-white px-5 py-3">
          <div className="flex flex-wrap items-center gap-5">
            <div>
              <div className="text-[11px] font-medium text-[#6e6e73]">
                Without AdamPI (Left)
              </div>
              <div className="font-mono text-[14px] font-semibold text-[#1d1d1f]">
                {rawTotals.tokens.toLocaleString()} tok · {fmtUsd(rawTotals.cost)}
              </div>
            </div>
            <div>
              <div className="text-[11px] font-medium text-[#6e6e73]">
                With AdamPI (Right)
              </div>
              <div className="font-mono text-[14px] font-semibold text-[#0071e3]">
                {neuroTotals.tokens.toLocaleString()} tok · {fmtUsd(neuroTotals.cost)}
              </div>
            </div>
            {pctSaved !== null && (
              <div>
                <div className="text-[11px] font-medium text-[#6e6e73]">
                  Real Savings Achieved
                </div>
                <div
                  className={`font-mono text-[14px] font-semibold ${
                    tokenDiff >= 0 ? "text-[#15803d]" : "text-[#b45309]"
                  }`}
                >
                  {tokenDiff >= 0 ? `-${tokenDiff.toLocaleString()} tok` : `+${Math.abs(tokenDiff)} tok`}{" "}
                  ({pctSaved}% {tokenDiff >= 0 ? "saved" : "delta"}) ·{" "}
                  {fmtUsd(Math.max(0, costDiff))} saved
                </div>
              </div>
            )}
          </div>

          {(rawDraft.trim() || neuroDraft.trim()) && (
            <button
              type="button"
              onClick={handleAskBoth}
              disabled={rawLoading || neuroLoading}
              className="rounded-full bg-[#0071e3] px-4 py-1.5 text-[12px] font-medium text-white hover:bg-[#0077ed] disabled:bg-[#d2d2d7]"
            >
              Send Same Prompt to Both
            </button>
          )}
        </div>
      )}

      {/* Quick Starter Chips */}
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#6e6e73]">
          <ShieldAlert className="h-3.5 w-3.5 text-[#15803d]" strokeWidth={1.5} />
          PII &amp; Injection Shield Active · Try:
        </span>
        {STARTER_PROMPTS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => {
              if (compareMode) {
                setRawDraft(q);
                setNeuroDraft(q);
              } else {
                setNeuroDraft(q);
              }
            }}
            className="max-w-full truncate rounded-full border border-[#d2d2d7] bg-white px-3 py-1 text-[11.5px] text-[#1d1d1f] transition-colors hover:bg-[#f5f5f7] sm:max-w-[290px]"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Main Chat Container: Smoothly Splits 1 -> 2 Columns */}
      <div
        className={`grid gap-4 transition-all duration-300 ${
          compareMode ? "grid-cols-1 lg:grid-cols-2" : "mx-auto max-w-[860px] grid-cols-1"
        }`}
      >
        {compareMode && (
          <ChatColumn
            title="Standard API (Without AdamPI)"
            subtitle={`Direct ${modelName} call · No Cache · Full Tools · Fixed High Thinking`}
            variant="raw"
            compareMode={compareMode}
            messages={rawMessages}
            draft={rawDraft}
            onDraftChange={setRawDraft}
            onSend={() => sendToRaw()}
            loading={rawLoading}
            columnTotals={rawTotals}
          />
        )}

        <ChatColumn
          title={
            compareMode
              ? "AdamPI Runtime (With Our System)"
              : "AdamPI Assistant"
          }
          subtitle={
            compareMode
              ? "VQ-IBC Budget + Micro-Cache + AST Math + Pruned Tools + PII Shield"
              : "ChatGPT-style workspace powered by AdamPI VQ-IBC & Security Shield"
          }
          variant="neuroroute"
          compareMode={compareMode}
          messages={neuroMessages}
          draft={neuroDraft}
          onDraftChange={setNeuroDraft}
          onSend={() => sendToNeuroRoute()}
          loading={neuroLoading}
          onCopyFromRaw={() => setNeuroDraft(lastRawUserMsg || "")}
          hasLastRawPrompt={compareMode && Boolean(lastRawUserMsg)}
          columnTotals={neuroTotals}
        />
      </div>

      {/* Optional Add Custom KB Document Modal */}
      {kbModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-xs">
          <div className="w-full max-w-lg rounded-[22px] border border-[#d2d2d7] bg-white p-6 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-[16px] font-semibold text-[#1d1d1f]">
                Add Custom Knowledge Document
              </h3>
              <button
                type="button"
                onClick={() => setKbModalOpen(false)}
                className="rounded-full p-1 text-[#6e6e73] hover:bg-[#f5f5f7] hover:text-[#1d1d1f]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mt-1 text-[12.5px] text-[#6e6e73]">
              The 19 pre-loaded docs are a sample Enterprise FinTech/Cloud Ops pack. Add your
              own notes, docs, or policies below to test custom FAISS RAG anytime.
            </p>
            <form onSubmit={handleAddKbDoc} className="mt-4 space-y-3">
              <input
                type="text"
                required
                value={docTitle}
                onChange={(e) => setDocTitle(e.target.value)}
                placeholder="Document title (e.g. Company Refund Policy 2026)"
                className="w-full rounded-xl border border-[#d2d2d7] px-3 py-2 text-[13px] focus:border-[#0071e3] focus:outline-none"
              />
              <textarea
                rows={4}
                required
                minLength={10}
                value={docContent}
                onChange={(e) => setDocContent(e.target.value)}
                placeholder="Paste document facts or policy text (min 10 chars)..."
                className="w-full rounded-xl border border-[#d2d2d7] px-3 py-2 text-[13px] focus:border-[#0071e3] focus:outline-none"
              />
              {docStatus && (
                <p className="text-[12px] font-medium text-[#15803d]">{docStatus}</p>
              )}
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setKbModalOpen(false)}
                  className="rounded-full border border-[#d2d2d7] px-4 py-1.5 text-[12.5px] font-medium text-[#6e6e73]"
                >
                  Close
                </button>
                <button
                  type="submit"
                  className="rounded-full bg-[#0071e3] px-4 py-1.5 text-[12.5px] font-medium text-white hover:bg-[#0077ed]"
                >
                  Index into FAISS KB
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
