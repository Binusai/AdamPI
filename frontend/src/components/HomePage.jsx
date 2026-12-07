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
  ShieldCheck,
  Terminal,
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

const CAPABILITIES = [
  {
    icon: GitBranch,
    tag: "01 · Execution Compiler",
    title: "Typed DAG Planning",
    desc: "Classifies complexity before dispatch and builds the smallest step-by-step execution graph required instead of sending bloated pipelines.",
  },
  {
    icon: Activity,
    tag: "02 · VQ-IBC Engine",
    title: "Adaptive Budget Control",
    desc: "Right-sizes output caps, reasoning effort, and compressed history dynamically while locking in deep verification on risky tasks.",
  },
  {
    icon: Database,
    tag: "03 · Smart Memory",
    title: "Slot-Verified Micro-Cache",
    desc: "Returns $0 instant answers for paraphrased repeats while validating cities, numbers, and dates to prevent false cache hits.",
  },
  {
    icon: Terminal,
    tag: "04 · Zero-LLM Offload",
    title: "Safe Python AST Sandbox",
    desc: "Computes arithmetic, percentages, statistics, and financial formulas deterministically in milliseconds with zero eval/exec exposure.",
  },
  {
    icon: ShieldCheck,
    tag: "05 · Quality Lock",
    title: "Evidence Auto-Escalation",
    desc: "Cross-checks math and policy grounding against hard evidence, upgrading model tier automatically only when verification fails.",
  },
  {
    icon: Lock,
    tag: "06 · Security Guard",
    title: "Pre-Call PII & Injection Shield",
    desc: "Redacts API keys, Luhn payment cards, SSNs, and emails before API transit, blocks prompt injection, and seals HMAC audit hashes.",
  },
];

export default function HomePage({ onOpenSystem, onOpenLiveChat, onOpenTokens, onOpenBenchmarks, health }) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [paused, setPaused] = useState(false);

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

        <div className="relative mx-auto grid max-w-[1220px] grid-cols-1 items-center gap-12 px-5 py-16 lg:grid-cols-12 lg:py-24">
          {/* Left Editorial Pitch */}
          <div className="lg:col-span-6">
            <div className="reveal-up inline-flex items-center gap-2 rounded-full border border-[#d2d2d7] bg-white px-3.5 py-1 text-[12px] font-medium text-[#6e6e73] shadow-2xs">
              <span className="dot-pulse h-2 w-2 rounded-full bg-[#0071e3]" />
              <span>AdamPi · Adaptive AI Inference Layer</span>
            </div>

            <h1 className="reveal-up-delay-1 mt-6 text-[40px] font-semibold leading-[1.06] tracking-[-0.035em] text-[#1d1d1f] sm:text-[54px]">
              Stop overpaying
              <br />
              for blind AI calls.
            </h1>

            <p className="reveal-up-delay-2 mt-5 max-w-[520px] text-[16.5px] leading-[1.55] text-[#6e6e73]">
              <strong className="font-medium text-[#1d1d1f]">AdamPi</strong> sits cleanly between your
              product and any LLM API — scrubbing secrets pre-call, offloading math locally, caching
              verified answers at $0, and cutting token burn without lowering accuracy.
            </p>

            {/* Primary Navigation CTAs */}
            <div className="reveal-up-delay-3 mt-8 flex flex-wrap items-center gap-3.5">
              <button
                type="button"
                onClick={onOpenLiveChat}
                className="group inline-flex items-center gap-2.5 rounded-full bg-[#0071e3] px-6 py-3 text-[14px] font-medium text-white shadow-sm transition-all duration-200 hover:bg-[#0077ed] hover:shadow-md"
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
                className="group inline-flex items-center gap-2.5 rounded-full border border-[#d2d2d7] bg-white px-6 py-3 text-[14px] font-medium text-[#1d1d1f] transition-all duration-200 hover:border-[#1d1d1f] hover:bg-[#f5f5f7]"
              >
                <Cpu className="h-4 w-4 text-[#6e6e73] group-hover:text-[#1d1d1f]" strokeWidth={1.65} />
                Check the System
              </button>
            </div>

            {/* Subtle Proof Strip */}
            <div className="reveal-up-delay-3 mt-9 flex flex-wrap items-center gap-6 border-t border-[#e5e5ea] pt-6">
              <div>
                <div className="font-mono text-[18px] font-semibold text-[#1d1d1f]">Up to 80%</div>
                <div className="text-[12px] text-[#6e6e73]">Token reduction on math &amp; QA</div>
              </div>
              <div className="h-7 w-px bg-[#e5e5ea]" />
              <div>
                <div className="font-mono text-[18px] font-semibold text-[#1d1d1f]">Zero Leak</div>
                <div className="text-[12px] text-[#6e6e73]">Pre-call API key &amp; PII mask</div>
              </div>
              <div className="h-7 w-px bg-[#e5e5ea]" />
              <div>
                <div className="font-mono text-[18px] font-semibold text-[#1d1d1f]">
                  {health?.has_live_provider ? "Live Gateway" : "Ready"}
                </div>
                <div className="text-[12px] text-[#6e6e73]">Side-by-side comparison</div>
              </div>
            </div>
          </div>

          {/* Right Animated Architectural Preview Card */}
          <div className="reveal-up-delay-2 lg:col-span-6">
            <div
              onMouseEnter={() => setPaused(true)}
              onMouseLeave={() => setPaused(false)}
              className="rounded-[26px] border border-[#d2d2d7] bg-[#f5f5f7]/90 p-5 shadow-[0_20px_50px_rgba(0,0,0,0.06)] backdrop-blur-sm sm:p-6"
            >
              {/* Scenario Selector Pills */}
              <div className="flex flex-wrap items-center justify-between gap-2 pb-4">
                <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Live Middleware Flow
                </span>
                <div className="flex items-center gap-1 rounded-full border border-[#d2d2d7] bg-white p-1">
                  {SCENARIOS.map((sc, idx) => (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => {
                        setPaused(true);
                        setActiveIdx(idx);
                      }}
                      className={`rounded-full px-3 py-1 text-[11.5px] font-medium transition-all ${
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
              <div className="rounded-2xl border border-[#d2d2d7] bg-white px-4 py-3">
                <div className="text-[10.5px] font-medium uppercase tracking-wider text-[#6e6e73]">
                  Incoming Prompt
                </div>
                <div className="mt-1 font-mono text-[13px] font-medium text-[#1d1d1f]">
                  {scenario.prompt}
                </div>
              </div>

              {/* Execution Steps */}
              <div className="mt-3 space-y-2">
                {scenario.steps.map((step) => (
                  <div
                    key={step.tag}
                    className="flex items-center justify-between rounded-xl border border-[#e5e5ea] bg-white px-3.5 py-2.5 transition-transform duration-200 hover:translate-x-0.5"
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="h-2 w-2 rounded-full bg-[#16a34a]" />
                      <span className="text-[12.5px] font-semibold text-[#1d1d1f]">
                        {step.tag}
                      </span>
                    </div>
                    <span className="font-mono text-[11.5px] text-[#6e6e73]">
                      {step.detail}
                    </span>
                  </div>
                ))}
              </div>

              {/* Before vs After Comparison Bar */}
              <div className="mt-4 grid grid-cols-2 gap-3">
                <div className="rounded-2xl border border-[#d2d2d7] bg-white p-3.5">
                  <div className="text-[11px] font-medium text-[#6e6e73]">
                    Without AdamPi
                  </div>
                  <div className="mt-1 font-mono text-[18px] font-semibold text-[#1d1d1f]">
                    {scenario.rawTokens}
                  </div>
                  <div className="font-mono text-[11.5px] text-[#6e6e73]">
                    {scenario.rawCost} · Unoptimized
                  </div>
                </div>

                <div className="rounded-2xl border border-[#0071e3]/35 bg-[#eff6ff]/70 p-3.5">
                  <div className="text-[11px] font-medium text-[#0071e3]">
                    With AdamPi
                  </div>
                  <div className="mt-1 font-mono text-[18px] font-semibold text-[#0071e3]">
                    {scenario.adampiTokens}
                  </div>
                  <div className="font-mono text-[11.5px] font-medium text-[#15803d]">
                    {scenario.adampiCost} · {scenario.saved}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Bento Architecture Grid */}
      <section className="mx-auto max-w-[1220px] px-5 py-16 sm:py-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="font-mono text-[11.5px] font-medium uppercase tracking-wider text-[#0071e3]">
              Inside AdamPi
            </span>
            <h2 className="mt-1.5 text-[28px] font-semibold tracking-[-0.025em] text-[#1d1d1f] sm:text-[34px]">
              Six layers working before a single token is wasted.
            </h2>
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

        <div className="mt-10 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon;
            return (
              <div
                key={cap.tag}
                className="group rounded-[22px] border border-[#e5e5ea] bg-[#f5f5f7]/65 p-6 transition-all duration-200 hover:-translate-y-0.5 hover:border-[#d2d2d7] hover:bg-white hover:shadow-[0_12px_30px_rgba(0,0,0,0.04)]"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-medium text-[#6e6e73]">
                    {cap.tag}
                  </span>
                  <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[#e5e5ea] bg-white text-[#1d1d1f] transition-colors group-hover:border-[#0071e3]/30 group-hover:text-[#0071e3]">
                    <Icon className="h-4 w-4" strokeWidth={1.6} />
                  </div>
                </div>
                <h3 className="mt-4 text-[17px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
                  {cap.title}
                </h3>
                <p className="mt-2 text-[13.5px] leading-relaxed text-[#6e6e73]">
                  {cap.desc}
                </p>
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
              Send the exact same prompt to a raw chatbot and AdamPi, then inspect your live token wallet.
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
