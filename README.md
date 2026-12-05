# NeuroRoute — Provider-Native AI Inference Compiler & Adaptive Runtime

> **SNH'26 National Hackathon · Problem Statement `SNH-AI-02` (Self-Optimizing AI Inference Architecture)**  
> **Core Thesis:** *"Don't just route the model. Compile the computation."*

---

## 1. Why NeuroRoute Is Different

Existing routers (`RouteLLM`, `FrugalGPT`, `LiteLLM`, `vLLM Semantic Router`) operate at the **inter-model dispatch layer**: they treat each LLM request as an opaque string and choose which endpoint receives it.

**NeuroRoute** compiles *both* the computational topology above the API **and** provider billing mechanics *inside* a single-API contract (`GEMINI_API_KEY`):

| System | Layer | What NeuroRoute Adds |
| :--- | :--- | :--- |
| **LiteLLM / OpenRouter** | Multi-provider proxy & fallbacks | Compiles requests into typed DAGs with deterministic tools, schema pruning, and cache-safe prefix serialization |
| **RouteLLM / FrugalGPT** | Learned weak/strong binary routing & cascades | Optimizes full computation (`Cache` / `AST Python` / `Local FAISS RAG` / `Fast` / `Heavy` / `Verifier`) under $U(P)$ |
| **vLLM Semantic Router** | Pool dispatch & bandit routing | Pre-call **Pruning vs. Cache-Floor Paradox** solver, generation-safe thinking control, slot-verified cache, and Measured vs. Estimated counterfactual replay |

---

## 2. Six Architectural Pillars

1. **Typed Intermediate Representation (`ExecutionIR`) & Multi-Objective DAG Compiler:** Compiles every request into a Pydantic-validated DAG (`CACHE_LOOKUP`, `RAG_RETRIEVE`, `PYTHON_SANDBOX`, `FAST_LLM`, `HEAVY_LLM`, `VERIFIER`) and optimizes $U(P) = Q(P) - \alpha C(P) - \beta L(P) - \gamma R(P)$ with hard `max_cost_usd` / `max_latency_ms` constraints.
2. **Pre-Call Implicit Cache-Boundary Compiler & Pruning vs. Cache-Floor Paradox Solver:** Serializes `system_instruction -> sorted_tools -> static_context -> dynamic_query` byte-identically and mathematically checks whether aggressive tool pruning would drop a static prefix below Gemini's `2,048` (2.5) or `4,096` (3.x/4.x) implicit cache floor—retaining full sorted schemas when preserving the 90–95% cache discount yields lower USD cost.
3. **Model-Generation-Aware Thinking Controller:** Emits `thinking_budget` (int) for Gemini 2.5 and `thinking_level` (`LOW`/`MEDIUM`/`HIGH`/`XHIGH`) for Gemini 3.x/4.x—preventing HTTP 400 mismatches and separating visible output tokens from hidden thinking tokens.
4. **Entity-Verified Semantic Micro-Cache (`<10ms`, `$0.00`):** Pairs `all-MiniLM-L6-v2` + `FAISS` with a deterministic **Constrained-Slot Verifier** (numbers, periods/dates, negations, entities, tenant ID) so high-similarity swaps like *"Mumbai"* vs. *"Delhi"* or *"Q1"* vs. *"Q3"* are blocked before serving.
5. **Evidence-Based Confidence Engine & Automatic Escalation:** Scores deterministic signals (`python_numeric_check`, `rag_grounding_score`, `schema_structural_check`, `risk_policy_check`) without asking the LLM *"how confident are you?"* and escalates with exact failure evidence unless hard budget caps force transparent `ABSTAIN`.
6. **Counterfactual Execution Replay, Safe-Prior `LinUCB`, & 50-Query Ablations:** Strictly separates **MEASURED** telemetry from **ESTIMATED** counterfactual alternatives and persists execution records in SQLite.

---

## 3. Setup & Run Commands

### Backend (FastAPI + Python 3.10+)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
copy .env.example .env   # Add GEMINI_API_KEY (or leave blank for labeled simulation mode)

# Run all 45 backend tests
.venv\Scripts\python.exe -m pytest -v backend\tests\

# Run 50-query benchmark & ablations CLI
.venv\Scripts\python.exe -m backend.core.benchmark_runner

# Start FastAPI server on port 8000
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Frontend (React + Vite + Tailwind CSS v4)
```powershell
cd frontend
npm install
npm run dev      # Opens http://localhost:5173 (proxies /api -> http://127.0.0.1:8000)
npm run build    # Production bundle check
```

---

## 4. Measured 50-Query Benchmark & Ablation Results

From [`backend/data/latest_benchmark.json`](backend/data/latest_benchmark.json) (`50` Enterprise FinTech & Cloud Ops queries, `simulated=True`, wall time `11.987s`):

| Variant | Acc % | Total Cost ($) | $/Correct ($) | vs Heavy | P50 / P95 (ms) | Thinking Tok | False Cache Prev / Srv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_heavy` | 96.0% | 1.12247 | 0.023385 | 0.0% | 1611.1 / 1615.0 | 19,200 | 0 / 0 |
| `fixed_cheap` | 30.0% | 0.00289 | 0.000192 | 99.7% | 320.0 / 320.1 | 0 | 0 / 0 |
| `naive_router` | 46.0% | 0.08982 | 0.003905 | 92.0% | 343.3 / 1486.8 | 2,048 | 0 / 6 |
| **`neuroroute_full`** | **100.0%** | **0.00687** | **0.000137** | **99.4%** | **360.1 / 369.5** | **3,200** | **8 / 0** |
| `ablation_no_semantic_cache` | 96.0% | 0.00801 | 0.000167 | 99.3% | 343.2 / 348.7 | 3,712 | 0 / 0 |
| `ablation_no_slot_verifier` | 84.0% | 0.00526 | 0.000125 | 99.5% | 355.7 / 369.1 | 2,304 | 0 / 6 |
| `ablation_no_cache_floor_solver` | 100.0% | 0.01282 | 0.000256 | 98.9% | 359.9 / 390.7 | 3,200 | 8 / 0 |
| `ablation_no_thinking_control` | 100.0% | 0.01235 | 0.000247 | 98.9% | 358.3 / 368.2 | 16,896 | 8 / 0 |

---

## 5. 90-Second Live Judge Demo Script

1. **0:00–0:15 — Framing & Honesty Badge:** Point to the top header (`LIVE GEMINI API` vs `OFFLINE SIMULATION`) and state the thesis: *"We don't just route models; we compile requests into DAGs, deterministic tools, and cache-floor-safe API payloads."*
2. **0:15–0:35 — Deterministic Offloading (`Preset 3: SLA Math`):** Click **3. SLA Math (Python Sandbox)**. Show the SVG DAG executing `PYTHON_SANDBOX` before `FAST_LLM` (`thinking_budget=0`) and `VERIFIER` passing `python_numeric_check = 100%`.
3. **0:35–0:55 — Cache-Floor Paradox & Repeat Hit (`Preset 2` -> `Preset 4`):** Click **2. Enterprise Policy RAG** (with Static Prefix on) to show the **Cache Boundary Inspector** predicting `YES` above the `2,048` floor. Then click **4. Cache Repeat** to show `<10ms`, `$0.00` short-circuit with `SKIPPED` LLM nodes.
4. **0:55–1:15 — Adversarial Boundary Proof (`Preset 5` + Sub-Floor):** Click **5. Adversarial Slot Swap (Mumbai -> Delhi)**. Show the amber **BLOCKED BY SLOT VERIFIER** banner (`Entity mismatch: delhi vs mumbai`) falling through to Delhi's real limit (`INR 75,000`). Toggle **Static Prefix** off on Preset 1 to prove the Boundary Inspector predicts `NO (BELOW FLOOR)` before the call.
5. **1:15–1:30 — Pareto & Ablation Evidence (`Tab 2` + `Tab 4`):** Switch to **50-Query Benchmark & Ablations** to highlight `100%` accuracy at `99.4%` lower cost than `fixed_heavy`, and how disabling the Slot Verifier drops accuracy to `84%` while disabling Thinking Control jumps thinking tokens `5.3x`.
