import { useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  GitBranch,
  Layers,
  Lock,
  MessageSquare,
  Scissors,
  ShieldCheck,
  Terminal,
  TrendingUp,
} from "lucide-react";

const SCENARIOS = [
  {
    id: "math",
    label: "Simple Math",
    prompt: '"Calculate 15% of 4200 + 250"',
    rawTokens: "1,879 tok",
    rawCost: "$0.00162",
    adampiTokens: "369 tok",
    adampiCost: "$0.00032",
    saved: "80% fewer tokens",
    steps: [
      { tag: "Security Guard", detail: "Clean prompt · 0 secrets leaked", status: "pass" },
      { tag: "Planner DAG", detail: "MATH_DATA -> AST Python Sandbox", status: "pass" },
      { tag: "Result Verified", detail: "Exact numeric output = 880.0", status: "pass" },
    ],
  },
  {
    id: "security",
    label: "With Secret Key",
    prompt: '"Email client@acme.io using key sk-demo89... private"',
    rawTokens: "2,140 tok",
    rawCost: "$0.00185",
    adampiTokens: "495 tok",
    adampiCost: "$0.00043",
    saved: "77% fewer tokens + Masked",
    steps: [
      { tag: "PII Redaction", detail: "Stripped email + sk- key pre-call", status: "pass" },
      { tag: "Tool Pruner", detail: "Dropped 11/12 unneeded schemas", status: "pass" },
      { tag: "HMAC Audit", detail: "Sealed cryptographic receipt stored", status: "pass" },
    ],
  },
  {
    id: "cache",
    label: "Repeat Question",
    prompt: '"What is 15% of 4200 + 250?" (rephrased)',
    rawTokens: "1,890 tok",
    rawCost: "$0.00164",
    adampiTokens: "0 API tok",
    adampiCost: "$0.00000",
    saved: "100% API cost eliminated",
    steps: [
      { tag: "FAISS Lookup", detail: "Similarity 0.96 -> candidate match", status: "pass" },
      { tag: "Slot Verifier", detail: "Verified numbers & entities match", status: "pass" },
      { tag: "Local Hit", detail: "Answered in <12ms at $0 API cost", status: "pass" },
    ],
  },
];

const FEATURES = [
  {
    icon: GitBranch,
    tag: "01 · Execution",
    title: "Smart Execution Planner",
    summary: "Classifies every prompt and compiles the smallest DAG plan required.",
    whatItIs:
      "A Typed IR compiler that classifies incoming requests as simple Q&A, math, doc lookup, multi-step, or high-risk before any model runs.",
    howUseful:
      "Stops sending easy questions through heavy pipelines — executing lightweight paths fast and keeping cost predictable.",
  },
  {
    icon: Activity,
    tag: "02 · Budget & Memory",
    title: "Adaptive Budget & History Compression",
    summary: "Right-sizes thinking effort, output caps, and old chat context.",
    whatItIs:
      "Our VQ-IBC controller dynamically sets output token budgets and thinking levels while compressing duplicate multi-turn chat history.",
    howUseful:
      "Removes bloated conversation tokens without losing key facts, while keeping deep reasoning active for complex or risky prompts.",
  },
  {
    icon: Scissors,
    tag: "03 · Prompt Shaping",
    title: "Tool Pruning & Cache Ordering",
    summary: "Drops unused tool schemas and locks static instructions upfront.",
    whatItIs:
      "Selects only relevant tools per prompt and serializes static system instructions deterministically ahead of the user query.",
    howUseful:
      "Prevents paying input tokens for unused tools on every message and enables provider KV prefix caching discounts.",
  },
  {
    icon: Database,
    tag: "04 · Smart Cache",
    title: "Entity-Verified Semantic Cache",
    summary: "Instant $0 memory that double-checks entities, numbers, and dates.",
    whatItIs:
      "Finds paraphrased repeat questions with FAISS vectors, then runs a slot verifier over cities, figures, dates, and negations.",
    howUseful:
      "Serves instant $0 answers on true repeats while blocking dangerous false hits like mixing up Mumbai vs. Delhi or 99.5% vs. 98%.",
  },
  {
    icon: Terminal,
    tag: "05 · Local Math",
    title: "Safe Python Math Sandbox",
    summary: "Solves arithmetic, stats, and financial formulas locally in milliseconds.",
    whatItIs:
      "An AST-restricted mathematical sandbox running calculations, percentages, mean/median, percentage growth, and compound interest without eval.",
    howUseful:
      "Eliminates LLM arithmetic hallucinations and cuts up to 80% of tokens with zero code-injection or filesystem risk.",
  },
  {
    icon: ShieldCheck,
    tag: "06 · Reliability",
    title: "Evidence Verification & Escalation",
    summary: "Verifies math and factual evidence before trusting any response.",
    whatItIs:
      "Deterministically validates outputs against Python sandbox results and retrieved facts instead of trusting AI self-confidence.",
    howUseful:
      "Escalates to a stronger model only when checks fail, and abstains cleanly if strict cost caps would be exceeded.",
  },
  {
    icon: TrendingUp,
    tag: "07 · Optimization",
    title: "Self-Learning Policy & Counterfactuals",
    summary: "Compares live cost vs. heavy baseline and tunes routing over time.",
    whatItIs:
      "Logs actual vs. counterfactual heavy-model cost in SQLite and runs a safe-prior LinUCB contextual bandit across executions.",
    howUseful:
      "Proves exact dollar savings per request and automatically improves routing accuracy as more verified queries run.",
  },
  {
    icon: Lock,
    tag: "08 · Security",
    title: "Enterprise Security Guard",
    summary: "Masks secrets pre-call, blocks injections, and seals HMAC audit logs.",
    whatItIs:
      "Redacts API keys, Luhn-checked payment cards, SSNs, and emails before transit, blocks prompt-injection overrides, and hashes every record.",
    howUseful:
      "Keeps confidential user secrets out of third-party AI logs and produces tamper-evident HMAC-SHA256 audit receipts.",
  },
];

export default function HomePage({ onOpenSystem, onOpenLiveChat, onOpenTokens, onOpenBenchmarks, health }) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [paused, setPaused] = useState(false);
  const [openFeatureIdx, setOpenFeatureIdx] = useState(null);

  useEffect(() => {
    if (paused) return undefined;
    const timer = setInterval(() => {
      setActiveIdx((i) => (i + 1) % SCENARIOS.length);
    }, 4200);
    return () => clearInterval(timer);
  }, [paused]);

  const scenario = SCENARIOS[activeIdx];

  return (
    <div className="bg-white text-[#1d1d1f]">
      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-[#e5e5ea]">
        <div className="editorial-grid-bg pointer-events-none absolute inset-0 opacity-35" />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-white/75 via-white/85 to-white" />

        <div className="relative mx-auto grid max-w-[1220px] grid-cols-1 items-center gap-9 px-4 py-10 sm:px-5 sm:py-16 lg:grid-cols-12 lg:gap-12 lg:py-24">
          {/* Left Editorial Pitch */}
          <div className="lg:col-span-6">
            <div className="reveal-up inline-flex items-center gap-2 rounded-full border border-[#d2d2d7] bg-white px-3 py-1 text-[11.5px] font-medium text-[#6e6e73] shadow-2xs sm:px-3.5 sm:text-[12px]">
              <span className="dot-pulse h-2 w-2 rounded-full bg-[#0071e3]" />
              <span>AdamPI · Adaptive AI Inference Layer</span>
            </div>

            <h1 className="reveal-up-delay-1 mt-5 text-[34px] font-semibold leading-[1.08] tracking-[-0.035em] text-[#1d1d1f] sm:mt-6 sm:text-[44px] lg:text-[54px]">
              Stop overpaying
              <br />
              for blind AI calls.
            </h1>

            <p className="reveal-up-delay-2 mt-4 max-w-[520px] text-[15px] leading-[1.55] text-[#6e6e73] sm:mt-5 sm:text-[16.5px]">
              <strong className="font-medium text-[#1d1d1f]">AdamPI</strong> sits cleanly between your
              product and any LLM API — scrubbing secrets pre-call, offloading math locally, caching
              verified answers at $0, and cutting token burn without lowering accuracy.
            </p>

            {/* Primary Navigation CTAs */}
            <div className="reveal-up-delay-3 mt-7 flex flex-col gap-3 sm:mt-8 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3.5">
              <button
                type="button"
                onClick={onOpenLiveChat}
                className="group inline-flex w-full items-center justify-center gap-2.5 rounded-full bg-[#0071e3] px-6 py-3 text-[14px] font-medium text-white shadow-sm transition-all duration-200 hover:bg-[#0077ed] hover:shadow-md sm:w-auto"
              >
                <MessageSquare className="h-4 w-4" strokeWidth={1.75} />
                Check the Live Working
                <ArrowRight
                  className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-0.5"
                  strokeWidth={1.75}
                />
              </button>

              <button
                type="button"
                onClick={onOpenSystem}
                className="group inline-flex w-full items-center justify-center gap-2.5 rounded-full border border-[#d2d2d7] bg-white px-6 py-3 text-[14px] font-medium text-[#1d1d1f] transition-all duration-200 hover:border-[#1d1d1f] hover:bg-[#f5f5f7] sm:w-auto"
              >
                <Cpu className="h-4 w-4 text-[#6e6e73] group-hover:text-[#1d1d1f]" strokeWidth={1.65} />
                Check the System
              </button>
            </div>

            {/* Subtle Proof Strip */}
            <div className="reveal-up-delay-3 mt-8 grid grid-cols-3 gap-3 border-t border-[#e5e5ea] pt-5 sm:mt-9 sm:flex sm:flex-wrap sm:items-center sm:gap-6 sm:pt-6">
              <div>
                <div className="font-mono text-[15px] font-semibold text-[#1d1d1f] sm:text-[18px]">Up to 80%</div>
                <div className="text-[11px] text-[#6e6e73] sm:text-[12px]">Token reduction on math &amp; QA</div>
              </div>
              <div className="hidden h-7 w-px bg-[#e5e5ea] sm:block" />
              <div>
                <div className="font-mono text-[15px] font-semibold text-[#1d1d1f] sm:text-[18px]">Zero Leak</div>
                <div className="text-[11px] text-[#6e6e73] sm:text-[12px]">Pre-call API key &amp; PII mask</div>
              </div>
              <div className="hidden h-7 w-px bg-[#e5e5ea] sm:block" />
              <div>
                <div className="font-mono text-[15px] font-semibold text-[#1d1d1f] sm:text-[18px]">
                  {health?.has_live_provider ? "Live Gateway" : "Ready"}
                </div>
                <div className="text-[11px] text-[#6e6e73] sm:text-[12px]">Side-by-side comparison</div>
              </div>
            </div>
          </div>

          {/* Right Animated Architectural Preview Card */}
          <div className="reveal-up-delay-2 lg:col-span-6">
            <div
              onMouseEnter={() => setPaused(true)}
              onMouseLeave={() => setPaused(false)}
              className="rounded-[22px] border border-[#d2d2d7] bg-[#f5f5f7]/90 p-4 shadow-[0_20px_50px_rgba(0,0,0,0.06)] backdrop-blur-sm sm:rounded-[26px] sm:p-6"
            >
              {/* Scenario Selector Pills */}
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 sm:pb-4">
                <span className="font-mono text-[10.5px] font-medium uppercase tracking-wider text-[#6e6e73] sm:text-[11px]">
                  Live Middleware Flow
                </span>
                <div className="flex flex-wrap items-center gap-1 rounded-2xl border border-[#d2d2d7] bg-white p-1 sm:rounded-full">
                  {SCENARIOS.map((sc, idx) => (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => {
                        setPaused(true);
                        setActiveIdx(idx);
                      }}
                      className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition-all sm:px-3 sm:text-[11.5px] ${
                        idx === activeIdx
                          ? "bg-[#1d1d1f] text-white"
                          : "text-[#6e6e73] hover:text-[#1d1d1f]"
                      }`}
                    >
                      {sc.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Prompt Input Box */}
              <div className="rounded-2xl border border-[#d2d2d7] bg-white px-3.5 py-2.5 sm:px-4 sm:py-3">
                <div className="text-[10px] font-medium uppercase tracking-wider text-[#6e6e73] sm:text-[10.5px]">
                  Incoming Prompt
                </div>
                <div className="mt-1 break-words font-mono text-[12px] font-medium text-[#1d1d1f] sm:text-[13px]">
                  {scenario.prompt}
                </div>
              </div>

              {/* Execution Steps */}
              <div className="mt-3 space-y-2">
                {scenario.steps.map((step) => (
                  <div
                    key={step.tag}
                    className="flex flex-col items-start gap-0.5 rounded-xl border border-[#e5e5ea] bg-white px-3.5 py-2 transition-transform duration-200 hover:translate-x-0.5 sm:flex-row sm:items-center sm:justify-between sm:py-2.5"
                  >
                    <div className="flex items-center gap-2">
                      <span className="h-2 w-2 shrink-0 rounded-full bg-[#16a34a]" />
                      <span className="text-[12px] font-semibold text-[#1d1d1f] sm:text-[12.5px]">
                        {step.tag}
                      </span>
                    </div>
                    <span className="pl-4 font-mono text-[11px] text-[#6e6e73] sm:pl-0 sm:text-[11.5px]">
                      {step.detail}
                    </span>
                  </div>
                ))}
              </div>

              {/* Before vs After Comparison Bar */}
              <div className="mt-3.5 grid grid-cols-1 gap-2.5 min-[420px]:grid-cols-2 sm:mt-4 sm:gap-3">
                <div className="rounded-2xl border border-[#d2d2d7] bg-white p-3 sm:p-3.5">
                  <div className="text-[11px] font-medium text-[#6e6e73]">
                    Without AdamPI
                  </div>
                  <div className="mt-0.5 font-mono text-[16px] font-semibold text-[#1d1d1f] sm:mt-1 sm:text-[18px]">
                    {scenario.rawTokens}
                  </div>
                  <div className="font-mono text-[11px] text-[#6e6e73] sm:text-[11.5px]">
                    {scenario.rawCost} · Unoptimized
                  </div>
                </div>

                <div className="rounded-2xl border border-[#0071e3]/35 bg-[#eff6ff]/70 p-3 sm:p-3.5">
                  <div className="text-[11px] font-medium text-[#0071e3]">
                    With AdamPI
                  </div>
                  <div className="mt-0.5 font-mono text-[16px] font-semibold text-[#0071e3] sm:mt-1 sm:text-[18px]">
                    {scenario.adampiTokens}
                  </div>
                  <div className="font-mono text-[11px] font-medium text-[#15803d] sm:text-[11.5px]">
                    {scenario.adampiCost} · {scenario.saved}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Interactive Features Grid (8 Features with Hover/Tap Detail Overlay) */}
      <section className="mx-auto max-w-[1220px] px-4 py-14 sm:px-5 sm:py-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="font-mono text-[11.5px] font-medium uppercase tracking-wider text-[#0071e3]">
              Features
            </span>
            <h2 className="mt-1.5 text-[26px] font-semibold tracking-[-0.025em] text-[#1d1d1f] sm:text-[34px]">
              Eight core features working on every prompt.
            </h2>
            <p className="mt-1.5 text-[13.5px] text-[#6e6e73]">
              Hover any feature card (or tap on mobile) to inspect what it is and how it helps.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenBenchmarks}
            className="inline-flex items-center gap-1.5 rounded-full border border-[#d2d2d7] bg-white px-4 py-2 text-[12.5px] font-medium text-[#1d1d1f] transition-colors hover:bg-[#f5f5f7]"
          >
            <Layers className="h-3.5 w-3.5 text-[#6e6e73]" strokeWidth={1.6} />
            Explore 50-Query Benchmarks
          </button>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((feat, idx) => {
            const Icon = feat.icon;
            const isOpen = openFeatureIdx === idx;
            return (
              <div
                key={feat.tag}
                role="button"
                tabIndex={0}
                onClick={() => setOpenFeatureIdx(isOpen ? null : idx)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setOpenFeatureIdx(isOpen ? null : idx);
                  }
                }}
                className="group relative flex min-h-[248px] cursor-pointer flex-col justify-between overflow-hidden rounded-[22px] border border-[#e5e5ea] bg-[#f5f5f7]/70 p-5 text-left transition-all duration-200 hover:-translate-y-0.5 hover:border-[#0071e3]/40 hover:bg-white hover:shadow-[0_14px_34px_rgba(0,0,0,0.06)] focus:outline-none focus:ring-2 focus:ring-[#0071e3]/35"
              >
                {/* Default Front View */}
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[11px] font-medium text-[#6e6e73]">
                      {feat.tag}
                    </span>
                    <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[#e5e5ea] bg-white text-[#1d1d1f] transition-colors group-hover:border-[#0071e3]/30 group-hover:text-[#0071e3]">
                      <Icon className="h-4 w-4" strokeWidth={1.6} />
                    </div>
                  </div>
                  <h3 className="mt-4 text-[16.5px] font-semibold leading-snug tracking-[-0.015em] text-[#1d1d1f]">
                    {feat.title}
                  </h3>
                  <p className="mt-2 text-[13px] leading-relaxed text-[#6e6e73]">
                    {feat.summary}
                  </p>
                </div>

                <div className="mt-4 flex items-center gap-1 text-[11.5px] font-medium text-[#0071e3]">
                  <span>Hover for details</span>
                  <ArrowRight className="h-3 w-3" strokeWidth={1.75} />
                </div>

                {/* Detailed Hover / Tap Overlay Window */}
                <div
                  className={`absolute inset-0 flex flex-col justify-between overflow-y-auto bg-white p-5 transition-all duration-250 ease-out ${
                    isOpen
                      ? "pointer-events-auto translate-y-0 opacity-100"
                      : "pointer-events-none translate-y-2 opacity-0 group-hover:pointer-events-auto group-hover:translate-y-0 group-hover:opacity-100 group-focus-visible:pointer-events-auto group-focus-visible:translate-y-0 group-focus-visible:opacity-100"
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 border-b border-[#f0f0f3] pb-2">
                      <span className="truncate text-[13.5px] font-semibold text-[#1d1d1f]">
                        {feat.title}
                      </span>
                      <Icon className="h-3.5 w-3.5 shrink-0 text-[#0071e3]" strokeWidth={1.7} />
                    </div>

                    <div className="mt-2.5 space-y-2">
                      <div>
                        <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#0071e3]">
                          What it is
                        </div>
                        <p className="mt-0.5 text-[12px] leading-[1.45] text-[#1d1d1f]">
                          {feat.whatItIs}
                        </p>
                      </div>
                      <div>
                        <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#15803d]">
                          How it&apos;s useful
                        </div>
                        <p className="mt-0.5 text-[12px] leading-[1.45] text-[#6e6e73]">
                          {feat.howUseful}
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Clean Bottom Action Strip */}
      <section className="border-t border-[#e5e5ea] bg-[#f5f5f7]">
        <div className="mx-auto flex max-w-[1220px] flex-wrap items-center justify-between gap-6 px-5 py-12">
          <div>
            <h3 className="text-[22px] font-semibold tracking-[-0.02em] text-[#1d1d1f]">
              See the difference side by side.
            </h3>
            <p className="mt-1 text-[14px] text-[#6e6e73]">
              Send the exact same prompt to a raw chatbot and AdamPI, then inspect your live token wallet.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onOpenTokens}
              className="rounded-full border border-[#d2d2d7] bg-white px-5 py-2.5 text-[13px] font-medium text-[#1d1d1f] hover:bg-[#f5f5f7]"
            >
              View Tokens &amp; Cost
            </button>
            <button
              type="button"
              onClick={onOpenSystem}
              className="rounded-full border border-[#d2d2d7] bg-white px-5 py-2.5 text-[13px] font-medium text-[#1d1d1f] hover:bg-[#f5f5f7]"
            >
              Check the System
            </button>
            <button
              type="button"
              onClick={onOpenLiveChat}
              className="inline-flex items-center gap-2 rounded-full bg-[#0071e3] px-5 py-2.5 text-[13px] font-medium text-white hover:bg-[#0077ed]"
            >
              Check the Live Working
              <ArrowRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
