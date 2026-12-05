# NeuroRoute — System Architecture & Engineering Constitution

> **SNH'26 National Hackathon · Problem Statement `SNH-AI-02` (Self-Optimizing AI Inference Architecture)**  
> **Core Motto:** *"Don't just route the model. Compile the computation."*

---

## 1. Core Thesis & Architectural Synthesis

Most routing projects (`RouteLLM`, `LiteLLM`, `OpenRouter`, `FrugalGPT`, `vLLM Semantic Router`) operate at the **inter-model dispatch layer**: they treat each LLM call as an opaque black box and only decide *which endpoint* receives the raw prompt.

**NeuroRoute** is a **Provider-Native AI Inference Compiler & Adaptive Execution Runtime** that operates *both* above and inside the API contract:

1. **Above the API (Compiler & Runtime):** Compiles every incoming request into a typed Intermediate Representation (`ExecutionIR`), generates candidate computational DAGs (knowing when *not* to call an LLM—offloading arithmetic to a deterministic Python sandbox, policy lookup to local FAISS retrieval, and verified repeats to a slot-checked micro-cache), and scores feasible plans under a multi-objective utility function.
2. **Inside the API Contract (Provider-Native Economics):** Treats provider billing mechanics—specifically **Gemini Implicit Prefix Caching thresholds** and **model-generation-specific thinking controls**—as first-class compiler targets. It solves the **Pruning vs. Cache-Floor Paradox** *before* the API call, predicts cache eligibility pre-call, and verifies predictions against live `usage_metadata` post-call.

### Competitive Differentiation Matrix

| System | Primary Optimization Layer | Key Blind Spot | How NeuroRoute Differs |
| :--- | :--- | :--- | :--- |
| **LiteLLM / OpenRouter** | Unified proxy & static/fallback routing | Sends uncompiled prompts, unpruned tool schemas, and bustable prefixes; zero deterministic offloading | Compiles requests into DAGs with deterministic tools, schema pruning/ordering, and billing-aware serialization |
| **RouteLLM / FrugalGPT** | Learned weak/strong binary routing & cascades | Pure model selection; ignores single-API prefix cache floors, thinking-token burn, and tool execution | Optimizes *computational topology* (cache / Python / RAG / model tier / verifier) and internal API parameters |
| **vLLM Semantic Router** | Online bandit routing & static semantic rules across model pools | Self-hosted pool dispatch; no Gemini implicit cache-floor math, no entity-slot cache verifier, no counterfactual replay | Single-API & multi-tier economics, constrained-slot semantic cache guard, and live Measured vs. Counterfactual auditability |

### Synthesis of Design Critiques (Why Every Layer Earns Its Place)

* **Adopted from Systems/Compiler Architecture:** Typed `ExecutionIR`, multi-objective candidate DAG scoring, deterministic capability registry (Python AST sandbox, local FAISS RAG, multimodal Vision/Audio), evidence-based verification & escalation, counterfactual replay, and a reproducible ablation suite.
* **Adopted from Adversarial Telemetry Audit:**
  * *No fake compiler claims:* Explicitly defines compilation as transforming requests into typed `ExecutionIR` -> executable DAGs + byte-identical prefix layouts.
  * *No fake confidence or logprob aborts:* Replaces unreliable mid-stream entropy aborts (where provider prefill/generated tokens are still billed and logprobs are inconsistent) with **post-step verifiable evidence checks** (sandbox pass/fail, entity grounding, schema validation).
  * *Honest online learning:* Initializes `LinUCB` from offline benchmark priors with strict constraint guards rather than claiming RL converges from zero in a 10-request demo.
  * *Falsifiable boundary proof:* Turns failure cases (e.g., prefix below model cache threshold) into live proof via a **Pre-Call Cache Boundary Inspector**.

---

## 2. The 6 Architectural Pillars

### Pillar 1: Typed Intermediate Representation (`ExecutionIR`) & Multi-Objective DAG Compiler

Every request enters a lightweight **Request Analyzer** and compiles into a strict Pydantic-validated `ExecutionIR`:

```json
{
  "request_id": "req_01J...",
  "task_type": "data_analysis | factual_qa | policy_rag | code_math | vision | audio | general",
  "modalities": ["text"],
  "complexity": "trivial | low | medium | high",
  "risk_level": "low | medium | high",
  "constraints": {
    "max_cost_usd": 0.02,
    "max_latency_ms": 4000,
    "alpha_cost_weight": 0.5,
    "beta_latency_weight": 0.2,
    "gamma_risk_weight": 0.3
  },
  "required_capabilities": ["python_sandbox", "fast_llm", "verifier"],
  "extracted_slots": {
    "entities": ["Q3", "Acme"],
    "numbers": [42.5],
    "dates": ["2026"],
    "negations": []
  },
  "candidate_plans": []
}
```

For each `ExecutionIR`, the **DAG Compiler** synthesizes 2–5 valid execution plans from typed node primitives (`semantic_cache`, `local_rag`, `python_sandbox`, `file_parser`, `fast_llm`, `balanced_llm`, `heavy_llm`, `vision_llm`, `verifier`), validates acyclicity, filters out plans violating hard budgets ($C(P) > C_{\max}$ or $L(P) > L_{\max}$), and maximizes:

$$U(P) = Q(P) - \alpha C(P) - \beta L(P) - \gamma R(P)$$

Where $Q(P) \in [0, 1]$ is expected quality from prior calibration + bandit adjustments, $C(P)$ is normalized estimated USD cost, $L(P)$ is normalized expected latency, $R(P)$ is operational/hallucination risk, and $\alpha$ is exposed live as the **"Frugal vs. Max-Accuracy"** control.

---

### Pillar 2: Pre-Call Implicit Cache-Boundary Compiler & "Pruning vs. Cache-Floor Paradox" Solver

Gemini's implicit prefix caching grants ~90–95% input discounts on the cached prefix **if and only if** a byte-identical prefix crosses model-specific token thresholds:
* **Gemini 2.5 Flash / Pro:** `2,048` tokens (approx. floor; model-configurable in registry)
* **Gemini 3.x / Gemini 4 models:** `4,096` tokens (or model-specific floor in registry)

#### The Pruning vs. Cache-Floor Paradox
Suppose a request has `1,800` tokens of system instruction + static knowledge base and `2,500` tokens of tool schemas (`4,300` total static prefix), targeting a model with a `4,096`-token cache floor (`$3.00/1M` uncached vs. `$0.15/1M` cached input):
* **Naive Pruning:** Prunes unused tools down to `1,400` tokens $\rightarrow$ prefix shrinks to `3,200` tokens (< `4,096` floor) $\rightarrow$ **0 cached tokens**. Total input cost = `(3,200 + dynamic) * $3.00/1M`.
* **Cache-Floor-Aware Compilation:** Retains deterministically sorted tools so prefix = `4,300` tokens ($\ge 4,096$) $\rightarrow$ **4,300 tokens cached at 95% off**. Effective prefix cost = `4,300 * $0.15/1M` $\approx$ equivalent to **215 uncached tokens**!

#### Mathematical Solver (Evaluated Pre-Call)
Given static components $S = \text{system} + \text{kb}$, full sorted tools $T_{\text{all}}$, pruned minimal tools $T_{\text{pruned}}$, dynamic query tail $D$, model cache floor $F_m$, uncached input rate $r_{\text{in}}$, and cached input rate $r_{\text{cache}}$:

1. Compute unpruned prefix tokens $N_{\text{full}} = \text{tok}(S + T_{\text{all}})$ and pruned prefix tokens $N_{\text{pruned}} = \text{tok}(S + T_{\text{pruned}})$.
2. **Case A ($N_{\text{pruned}} \ge F_m$):** Both hit cache; **Prune + Cache** strictly dominates.
3. **Case B ($N_{\text{full}} < F_m$):** Neither can hit cache; **Prune** strictly dominates (cuts raw input tokens).
4. **Case C ($N_{\text{pruned}} < F_m \le N_{\text{full}}$ — The Paradox Zone):** Compare estimated input cost across shared session reuse horizon $k \ge 1$ (amortizing cold cache write vs. warm cache hits):
   $$\text{Cost}_{\text{keep}} = N_{\text{full}} \cdot r_{\text{cache}} + D \cdot r_{\text{in}}, \quad \text{Cost}_{\text{prune}} = (N_{\text{pruned}} + D) \cdot r_{\text{in}}$$
   If $\text{Cost}_{\text{keep}} < \text{Cost}_{\text{prune}}$ (and prefix matches session/task-family cache warm state), **preserve full deterministic sorted prefix**; otherwise **prune**.

#### Canonical Byte-Identical Serialization Order
```text
[1. Static System Instruction] -> [2. Sorted Tool Schemas (JSON keys sorted)] -> [3. Static KB Context] -> [4. Dynamic User Query / Per-Turn Vars]
```
The **Boundary Inspector** emits pre-call predictions (`estimated_prefix_tokens`, `model_cache_floor`, `paradox_mode_triggered`, `expected_cache_hit`, `expected_cached_tokens`) and compares them post-call against `usage_metadata.cached_content_token_count`.

---

### Pillar 3: Model-Generation-Aware Thinking Controller

Hidden reasoning/thinking tokens are billed at expensive output token rates and consume `max_output_tokens`. Furthermore, Gemini generations expose incompatible control surfaces:
* **Gemini 2.5 family:** Accepts integer `thinking_budget` (e.g., `0`, `512`, `4096`). Sending `thinking_level` fails.
* **Gemini 3.x / Gemini 4 family:** Uses enum `thinking_level` (`LOW`, `MEDIUM`, `HIGH`, and `XHIGH` where supported); sending legacy integer `thinking_budget` or unsupported `MINIMAL` triggers `HTTP 400` or undefined behavior.

Our **Generation Policy Adapter** maps `(model_id, task_complexity, risk_level, escalation_state)` via a validated capability matrix:
* **Trivial / Deterministic-backed / Formatting nodes:** Clamp to `thinking_budget=0` (2.5) or `thinking_level="LOW"` (3.x/4).
* **Balanced / Multi-step RAG:** Moderate budget (`512` or `MEDIUM`).
* **Complex / High-risk / Escalated Retry:** Full reasoning (`4096` or `HIGH`).
* **Strict Accounting:** Separates `visible_output_tokens` (`candidates_token_count`) from `hidden_thinking_tokens` (`thoughts_token_count`) in telemetry and USD cost calculation.

---

### Pillar 4: Entity-Verified Semantic Micro-Cache (`<10ms`, `\$0.00`)

Plain vector caching fails on high-similarity / opposite-truth pairs (e.g., *"What was Beijing Q3 revenue?"* vs. *"What was Shanghai Q3 revenue?"* $\rightarrow$ cosine $\approx 0.95$).

NeuroRoute pairs local `all-MiniLM-L6-v2` embeddings + `FAISS` (`IndexFlatIP` on L2-normalized vectors) with a deterministic **Constrained-Slot Verifier**:
1. Extract constrained slots on both incoming query and candidate cached query:
   * Proper nouns / entities (case-normalized + boundary-matched)
   * Numeric literals & percentages (`42`, `2026`, `15%`)
   * Dates / quarters / temporal markers (`Q1`, `2025-03`)
   * Negation / polarity markers (`not`, `never`, `without`, `exclude`, `except`)
   * Tenant / namespace ID (prevents cross-tenant data leaks)
2. Even if cosine similarity $\ge \tau_{\text{sim}}$ (e.g., `0.92`), **reject the cache hit** if constrained slots disagree or tenant mismatches. Record the rejection reason (`slot_mismatch: Beijing != Shanghai`) in execution telemetry so the UI proves the false hit was caught.

---

### Pillar 5: Evidence-Based Confidence Engine & Automatic Escalation

NeuroRoute **never** asks an LLM *"How confident are you?"*. Confidence $C_{\text{ev}} \in [0, 1]$ is computed deterministically from verifiable execution artifacts:

| Signal | Verification Mechanism | Failure Triggers |
| :--- | :--- | :--- |
| **Tool / Code Verification** | Python AST sandbox exit code, assertions, numeric tolerance check against LLM-cited numbers | Syntax/runtime error, timeout, or arithmetic mismatch |
| **RAG Grounding** | Entity & numeric overlap between generated claims and retrieved FAISS chunks | Unsupported entity/number in high-risk policy answer |
| **Schema & Format Check** | Pydantic / JSON schema validation & required constraint satisfaction | Missing required fields or invalid JSON |
| **Capability Agreement** | Optional cross-check on escalated high-risk paths | Unresolved contradiction |

**Escalation Policy:**
* **Pass ($C_{\text{ev}} \ge \tau_{\text{pass}}$):** Return answer and terminate.
* **Verify ($C_{\text{ev}} \in [\tau_{\text{esc}}, \tau_{\text{pass}})$):** Run targeted deterministic check or retrieve additional chunks if budget remains.
* **Escalate ($C_{\text{ev}} < \tau_{\text{esc}}$ or hard validation failure):** Automatically escalate to the heavy reasoning tier, injecting the **exact failure evidence** (e.g., sandbox traceback, missing citation, or numeric discrepancy) so the heavy model resolves it in one shot. If budget is exhausted, abstain transparently with diagnostic details.

---

### Pillar 6: Counterfactual Replay, Safe-Prior `LinUCB`, & Ablation Suite

1. **Counterfactual Execution Replay:** Alongside the **Actual Executed Path (Measured)**, the compiler outputs 2–3 **Counterfactual Plans (Estimated)** (e.g., *Fixed Heavy Pro*, *Fixed Naive Uncached*, *Fast-Only*) with projected cost, latency, and why the optimizer rejected them (e.g., *"Rejected: exceeds alpha-weighted cost penalty"* or *"Rejected: fails deterministic arithmetic requirement"*).
2. **Telemetry Store (SQLite):** Logs every execution (`request_features`, `ir_json`, `plan_id`, `model_used`, `input_tokens`, `cached_tokens`, `visible_output_tokens`, `thinking_tokens`, `latency_ms`, `cost_usd`, `cache_prediction_matched`, `verification_passed`, `escalated`, `reward`).
3. **Safe-Prior `LinUCB` Optimizer:** Operates over a small, bounded discrete arm set (candidate plan archetypes), initialized with offline benchmark priors (no cold-start random thrashing), constrained to never pick plans violating hard user cost/latency caps or high-risk verification rules.
4. **Ablation Benchmark Runner:** Evaluates fixed baselines (`Fixed Heavy`, `Fixed Cheap`) vs. `Full NeuroRoute` and ablated variants (`w/o Cache-Floor Solver`, `w/o Thinking Controller`, `w/o Slot-Verified Cache`, `w/o Python Sandbox/Escalation`).

---

## 3. Exact Repository & Module Boundaries

```text
d:/Adampi/
├── ARCHITECTURE.md                  # This master blueprint
├── README.md                        # Setup, benchmark commands, architecture summary
├── .env.example                     # GEMINI_API_KEY, model defaults, DB path
├── backend/
│   ├── pyproject.toml               # Python 3.10+ dependencies & pytest config
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, CORS, lifespan, routers
│   │   ├── config.py                # Env settings, model pricing & cache-floor registry
│   │   ├── schemas/
│   │   │   ├── ir.py                # ExecutionIR, Constraints, SlotExtraction, DAGNode/Plan
│   │   │   ├── telemetry.py         # MeasuredTelemetry, CacheBoundaryReport, CounterfactualPlan
│   │   │   └── api.py               # Request/Response DTOs for /compile, /execute, /benchmarks
│   │   ├── compiler/
│   │   │   ├── analyzer.py          # Request Analyzer -> TaskType, Risk, Complexity, Slots
│   │   │   ├── cache_compiler.py    # Canonical prefix serializer + Pruning vs Cache-Floor solver
│   │   │   ├── thinking_policy.py   # Generation-aware thinking adapter (2.5 vs 3.x/4)
│   │   │   ├── dag_compiler.py      # Candidate DAG generator & U(P) multi-objective scorer
│   │   │   └── counterfactual.py    # Counterfactual plan estimator & rejection explainer
│   │   ├── cache/
│   │   │   ├── embedder.py          # Local all-MiniLM-L6-v2 wrapper (lazy singleton + fallback)
│   │   │   ├── slot_verifier.py     # Constrained-slot extractor & compatibility verifier
│   │   │   └── semantic_cache.py    # Tenant-isolated FAISS micro-cache + metrics
│   │   ├── tools/
│   │   │   ├── python_sandbox.py    # Restricted AST-validated subprocess/exec math & CSV sandbox
│   │   │   ├── rag_retriever.py     # Local FAISS document/policy chunk indexer & retriever
│   │   │   ├── file_parser.py       # CSV / text / JSON structured extractor
│   │   │   └── tool_registry.py     # Tool schemas + TF-IDF/embedding relevance pruner
│   │   ├── providers/
│   │   │   ├── base.py              # Provider interface & normalized usage telemetry struct
│   │   │   └── gemini_client.py     # google-genai adapter, usage_metadata parser, retry/backoff
│   │   ├── runtime/
│   │   │   ├── executor.py          # Async DAG scheduler (topological parallel execution)
│   │   │   ├── confidence.py        # Evidence-based confidence scorer
│   │   │   └── escalation.py        # Escalation controller with failure-evidence injection
│   │   ├── learning/
│   │   │   ├── telemetry_store.py   # SQLite persistence for execution records
│   │   │   └── linucb.py            # Safe-prior contextual bandit over plan archetypes
│   │   └── api/
│   │       └── routes.py            # REST endpoints: /execute, /inspect, /telemetry, /benchmarks
│   └── tests/                       # Unit + integration tests (pytest)
├── benchmarks/
│   ├── dataset.json                 # Curated multi-category eval set (math, RAG, adversarial cache, etc.)
│   └── run_ablation.py              # Reproducible baseline vs NeuroRoute vs ablation runner
└── frontend/
    ├── package.json
    ├── vite.config.ts
    ├── tailwind.config.js
    └── src/
        ├── App.tsx                  # Inference Control Plane shell
        ├── types/neuroroute.ts      # Mirrored TS interfaces matching backend schemas
        ├── components/
        │   ├── RequestPlayground.tsx     # Prompt, file/image upload, tenant ID, alpha/budget sliders
        │   ├── DagVisualizer.tsx         # Live compiled ExecutionIR & highlighted DAG execution
        │   ├── CacheBoundaryPanel.tsx    # Pre-call prediction vs post-call cached_content_token_count
        │   ├── TelemetryBreakdown.tsx    # Input / Cached / Visible Output / Thinking tokens + USD + ms
        │   ├── ConfidenceEscalation.tsx  # Evidence signals + escalation trace
        │   ├── CounterfactualPanel.tsx   # Measured Path vs Estimated Counterfactuals
        │   └── BenchmarkDashboard.tsx    # Baseline vs NeuroRoute & ablation charts
        └── api/client.ts            # Typed API client
```

### Strict Dependency Rule
* `schemas/` has **zero** internal imports.
* `compiler/` depends only on `schemas/`, `config.py`, and `tools/tool_registry.py` (never calls live LLMs).
* `cache/` and `tools/` depend only on `schemas/` and `config.py`.
* `providers/` depends only on `schemas/` and `config.py`.
* `runtime/` orchestrates `compiler/`, `cache/`, `tools/`, `providers/`, and `learning/`.
* `api/` is a thin HTTP layer over `runtime/` and `learning/`.

---

## 4. End-to-End Data Flow

```mermaid
flowchart TD
    U["User Request + Attachments + Tenant + Alpha/Budgets"] --> AN["1. Request Analyzer & Slot Extractor"]
    AN --> SC{"2. Entity-Verified Semantic Micro-Cache"}
    SC -- "Cosine >= Threshold AND Slots Match" --> HIT["Serve Cached Answer (<10ms, $0.00)"]
    SC -- "Miss or Slot Mismatch (Logged)" --> IR["3. Compile Typed ExecutionIR"]

    IR --> DAG["4. Candidate DAG Generator + U(P) Scorer + LinUCB Prior"]
    DAG --> CF["Emit Counterfactual Alternatives (Estimated)"]
    DAG --> SEL["Select Optimal Feasible Plan P*"]

    SEL --> CC["5. Cache-Boundary Compiler (Prune vs Cache-Floor Solver) + Thinking Policy Adapter"]
    CC --> BPI["Emit Pre-Call Prediction (expected_cache_hit, floor, prefix_tokens)"]

    BPI --> RT["6. Adaptive DAG Runtime (Topological Async Execution)"]
    RT --> T1["Deterministic Tools (Python AST Sandbox / CSV / Local FAISS RAG)"]
    RT --> M1["Gemini API Call (Canonical Prefix + Generation-Safe Thinking Param)"]

    T1 --> CONF["7. Evidence-Based Confidence Engine"]
    M1 --> CONF

    CONF -- "Pass >= tau_pass" --> OUT["8. Final Response + Measured Telemetry + Live Boundary Proof"]
    CONF -- "Fail / Low Confidence & Budget Allows" --> ESC["Escalate to Heavy Tier (Inject Exact Failure Evidence)"]
    ESC --> CONF

    OUT --> DB[("SQLite Telemetry Store + Safe-Prior LinUCB Update")]
```

---

## 5. Strict Engineering Invariants

1. **Measured vs. Counterfactual Separation (Zero Fabrication):**
   Every numeric field in API responses and UI payloads must belong either to `measured_telemetry` (directly parsed from `google-genai` `usage_metadata`, `time.perf_counter()`, and local component timings) or `counterfactual_estimates` (explicitly marked `is_estimated: true`). Never fabricate token counts or fake confidence percentages.
2. **Pre-Call Cache Truthfulness:**
   The Cache-Boundary Compiler must calculate and record `expected_cache_hit` and `predicted_cached_tokens` *before* calling Gemini, then verify against `usage_metadata.cached_content_token_count` *after* the call. If prefix tokens < model floor, it must predict `False` / `0`.
3. **Zero HTTP 400 Parameter Mismatches:**
   `ThinkingPolicyAdapter` must never emit `thinking_budget` to Gemini 3.x/4 models or `thinking_level` to Gemini 2.5 models. Model capability profiles live in one central registry (`config.py`) tested in unit tests.
4. **Constrained-Slot Cache Safety & Tenant Isolation:**
   Semantic cache lookups are strictly scoped by `tenant_id` (and knowledge-base version hash) and must pass exact slot verification (entities, numbers, dates, negations) before returning a hit.
5. **Safe Deterministic Execution:**
   `python_sandbox.py` must validate AST nodes before execution (disallowing imports like `os`, `sys`, `subprocess`, `socket`, file writes outside scratch, and network access) and enforce hard execution timeouts.
6. **API Resilience & Rate-Limit Handling:**
   `gemini_client.py` must handle `429` / transient `5xx` errors with bounded exponential backoff, respect `max_cost_usd` / `max_latency_ms` budgets, and support clean test mocking without requiring live API keys during `pytest` unit runs.
7. **Deterministic Byte-Identical Prefix Serialization:**
   All tool schemas and metadata serialized into the static prefix must sort dictionary keys (`sort_keys=True`) and sort tool names lexicographically so minor insertion-order changes never bust Gemini's prefix cache.

---

## 6. 5-Stage Incremental Build Plan

| Stage | Scope | Verification Gate (`pytest`) |
| :--- | :--- | :--- |
| **Prompt 1** | Core schemas (`ExecutionIR`, `Telemetry`), model capability/pricing registry, `ThinkingPolicyAdapter`, and `CacheBoundaryCompiler` (including Pruning vs. Cache-Floor Paradox solver) | Unit tests proving paradox boundary math, byte-identical serialization, and zero invalid thinking params across Gemini 2.5 / 3.x / 4 |
| **Prompt 2** | `EntityVerifiedSemanticCache` (`all-MiniLM-L6-v2` + `FAISS` + `SlotVerifier`), `PythonSandbox`, `FileParser`, and `LocalRAGRetriever` | Unit tests proving "Beijing vs Shanghai" rejection, tenant isolation, AST sandbox security/math accuracy, and RAG retrieval |
| **Prompt 3** | `GeminiClient` (`google-genai` integration + real `usage_metadata` extraction), `DAGCompiler` ($U(P)$ scoring + `CounterfactualEstimator`), `AdaptiveRuntime`, `ConfidenceEngine`, and `EscalationController` | Integration tests (mocked + optional live `GEMINI_API_KEY` smoke test) proving pre-call cache prediction vs telemetry & automatic escalation with failure evidence |
| **Prompt 4** | FastAPI endpoints, SQLite `TelemetryStore`, safe-prior `LinUCB`, and the reproducible `benchmarks/run_ablation.py` suite | End-to-end API tests + verified benchmark/ablation script execution |
| **Prompt 5** | React + Vite + Tailwind **Inference Control Plane UI** (`RequestPlayground`, `DagVisualizer`, `CacheBoundaryPanel`, `TelemetryBreakdown`, `CounterfactualPanel`, `BenchmarkDashboard`) | Frontend build/typecheck + live E2E verification across all 4 demo routes & adversarial cases |

---

## 7. Critical Analysis of Review Perspectives (AI 1 vs. AI 2)

| Dimension | AI 1 Perspective | AI 2 Perspective | NeuroRoute Resolution |
| :--- | :--- | :--- | :--- |
| **Core Identity** | Full 6-pillar Inference Compiler (`ExecutionIR` + DAG + multi-objective $U(P)$ + Tools + Escalation + Replay) | Narrow 3-layer Provider-Native Scheduler (Prefix Cache + Thinking Adapter + Slot Cache) | **Unify both:** Keep the full Compiler/DAG/Deterministic-Tool/Verification architecture required by `SNH-AI-02`, anchored on AI 2's provider-native prefix & thinking economics as the deepest technical differentiator. |
| **Live Demo Focus** | 4 end-to-end routes (simple, RAG, vision, CSV+math+escalation) | Live Cache Boundary Inspector including adversarial below-threshold demo | **Both work together:** The UI highlights *both* dynamic DAG route compilation *and* the live Pre-Call vs. Post-Call Cache Boundary Inspector. |
| **Confidence & Aborts** | Mid-stream entropy circuit-breaker (original) $\rightarrow$ replaced with Evidence-based Confidence Engine | Never fake logprob confidence or claim aborted streaming saves sunk prefill costs | **Fully aligned:** Deterministic evidence-based verification + targeted escalation with failure evidence. |
| **LinUCB Bandit** | Online RL over candidate plans initialized from offline benchmarks | Don't overclaim RL convergence in 4 days; keep it constrained and prior-backed | **Fully aligned:** Safe-prior `LinUCB` constrained by hard cost/latency/risk bounds, backed by benchmark ablations. |
