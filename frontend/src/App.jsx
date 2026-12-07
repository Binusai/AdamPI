import { useEffect, useState } from "react";
import { MessageSquare } from "lucide-react";
import { fetchHealth } from "./api";
import HomePage from "./components/HomePage";
import CompilerPlayground from "./components/CompilerPlayground";
import BenchmarkTab from "./components/BenchmarkTab";
import LiveProbeTab from "./components/LiveProbeTab";
import PolicyLedgerTab from "./components/PolicyLedgerTab";
import ChatComparePage from "./components/ChatComparePage";
import TokensCostPage from "./components/TokensCostPage";

const TABS = [
  { id: "home", label: "Home" },
  { id: "playground", label: "Playground" },
  { id: "chat", label: "Chatbot" },
  { id: "tokens", label: "Tokens & Cost" },
  { id: "benchmark", label: "Benchmarks" },
  { id: "probe", label: "Live Probe" },
  { id: "policy", label: "Ledger" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("home");
  const [health, setHealth] = useState(null);
  const [lastExecutionSimulated, setLastExecutionSimulated] = useState(null);
  const [lastIsLocalCacheHit, setLastIsLocalCacheHit] = useState(false);

  async function refreshHealth() {
    try {
      const h = await fetchHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    }
  }

  useEffect(() => {
    refreshHealth();
  }, []);

  const isLiveMode =
    lastExecutionSimulated !== null
      ? !lastExecutionSimulated
      : Boolean(health?.has_live_provider || health?.provider_mode?.startsWith("live_"));

  const modeLabel = lastIsLocalCacheHit
    ? "Local Cache Hit · $0 API Cost"
    : isLiveMode
    ? "Live API Connected"
    : "Offline Simulation";

  const modeBadgeClass = lastIsLocalCacheHit
    ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
    : isLiveMode
    ? "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]"
    : "border-[#fde68a] bg-[#fffbeb] text-[#b45309]";

  return (
    <div className="min-h-screen overflow-x-hidden bg-white text-[#1d1d1f]">
      {/* Sticky Frosted Header: Two-row clean layout on mobile/tablet, single row on desktop */}
      <header className="frosted-nav sticky top-0 z-30 border-b border-[#d2d2d7]">
        <div className="mx-auto flex max-w-[1320px] flex-col gap-1.5 px-3.5 py-2 sm:px-5 lg:h-[54px] lg:flex-row lg:items-center lg:justify-between lg:gap-3 lg:py-0">
          <div className="flex items-center justify-between gap-2">
            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setActiveTab("home")}
                className="text-[17px] font-semibold tracking-[-0.025em] text-[#1d1d1f] transition-opacity hover:opacity-75"
              >
                AdamPI
              </button>
              <span className="hidden shrink-0 whitespace-nowrap rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2 py-0.5 font-mono text-[10px] font-medium text-[#6e6e73] xl:inline-block">
                SNH-AI-02
              </span>
            </div>

            {/* Mobile Status Pill */}
            <span
              className={`inline-flex shrink-0 whitespace-nowrap items-center rounded-full border px-2 py-0.5 text-[10.5px] font-medium lg:hidden ${modeBadgeClass}`}
            >
              {modeLabel}
            </span>
          </div>

          <nav className="flex w-full items-center gap-1 overflow-x-auto pb-0.5 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden lg:w-auto lg:pb-0">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`shrink-0 whitespace-nowrap rounded-full px-2.5 py-1 text-[12px] font-medium transition-colors ${
                    active
                      ? "bg-[#1d1d1f] text-white"
                      : "text-[#6e6e73] hover:bg-[#f5f5f7] hover:text-[#1d1d1f]"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="hidden shrink-0 items-center gap-2 lg:flex">
            <span
              className={`inline-flex shrink-0 whitespace-nowrap items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${modeBadgeClass}`}
            >
              {modeLabel}
            </span>
            {health && (
              <span
                title="Built-in sample Enterprise FinTech & Cloud Ops KB docs for FAISS RAG testing (toggleable in Chatbot)"
                className="whitespace-nowrap font-mono text-[11px] text-[#6e6e73]"
              >
                Sample KB: {health.kb_chunks_loaded} Docs · {health.semantic_cache_size} Cached
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Editorial Hero Strip above Playground */}
      {activeTab === "playground" && (
        <section className="border-b border-[#d2d2d7] bg-white">
          <div className="mx-auto flex max-w-[1200px] flex-wrap items-end justify-between gap-4 px-5 py-8 sm:py-10">
            <div>
              <h1 className="max-w-3xl text-[32px] font-semibold leading-[1.1] tracking-[-0.03em] text-[#1d1d1f] sm:text-[42px]">
                Don&apos;t route the model.
                <br />
                Compile the computation.
              </h1>
              <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-[#6e6e73]">
                Pre-call prefix cache-floor optimization, deterministic Python &amp; FAISS offloading,
                generation-safe thinking controls, and verifiable counterfactual telemetry.
              </p>
            </div>

            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className="inline-flex items-center gap-2 rounded-full bg-[#0071e3] px-5 py-2.5 text-[13.5px] font-medium text-white shadow-xs transition-colors hover:bg-[#0077ed]"
            >
              <MessageSquare className="h-4 w-4" strokeWidth={1.6} />
              Open Chatbot &amp; Live Compare
            </button>
          </div>
        </section>
      )}

      {/* Main Content */}
      <main>
        {activeTab === "home" && (
          <HomePage
            health={health}
            onOpenSystem={() => setActiveTab("playground")}
            onOpenLiveChat={() => setActiveTab("chat")}
            onOpenTokens={() => setActiveTab("tokens")}
            onOpenBenchmarks={() => setActiveTab("benchmark")}
          />
        )}
        {activeTab === "playground" && (
          <CompilerPlayground
            defaultSimulate={!isLiveMode}
            onExecuted={(res) => {
              setLastExecutionSimulated(res.telemetry.is_simulated);
              setLastIsLocalCacheHit(res.telemetry.model_used === "semantic-micro-cache");
              refreshHealth();
            }}
          />
        )}
        {activeTab === "chat" && (
          <ChatComparePage
            onOpenTokensPage={() => setActiveTab("tokens")}
            onTelemetryUpdated={(res) => {
              if (res?.telemetry) {
                setLastExecutionSimulated(res.telemetry.is_simulated);
                setLastIsLocalCacheHit(
                  res.telemetry.model_used === "semantic-micro-cache"
                );
              }
              refreshHealth();
            }}
          />
        )}
        {activeTab === "tokens" && (
          <TokensCostPage onBackToChat={() => setActiveTab("chat")} />
        )}
        {activeTab === "benchmark" && <BenchmarkTab />}
        {activeTab === "probe" && <LiveProbeTab />}
        {activeTab === "policy" && <PolicyLedgerTab />}
      </main>
    </div>
  );
}
