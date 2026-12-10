# JSTR + Resource-Bounded CoT-RASP: Research & Execution Plan

*(Companion to [`paper/outline.md`](./outline.md) and [`paper/references.md`](./references.md))*

---

## 1. Adversarial Novelty Audit & Framing Adjustments

Before spending API/GPU budget, we audited all 4 claimed novelties against 2024–2026 literature:

| Claimed Novelty | Audit Verdict | Closest Prior Art | Required Framing Adjustment |
| :--- | :--- | :--- | :--- |
| **1. Iso-grid Zebra split (`backtracks=0` vs `>0`)** | **Partially Scooped** | Lin et al. (*ZebraLogic*, `arXiv:2502.01100`) already report Z3 conflict counts & note 0-conflict forward chaining; Varela et al. (`arXiv:2507.01231`) flag length/size confounds. | Hold grid size $N \times M$, clue count, and output length **strictly fixed** so $(N!)^M$ does not co-vary with conflicts; isolate the exact **AC-3 / unit-propagation (`backtracks=0`) vs. irreducible branching (`backtracks>0`)** phase transition. |
| **2. Resource-Bounded CoT-RASP & 2D multiplicative frontier ($N_{\text{eff}} \cdot c \approx \text{const}$)** | **Novel** | CoT C-RASP (Jiang et al., `arXiv:2511.20038`) & Merrill–Sabharwal (`arXiv:2310.07923`) are noiseless/asymptotic; Snell et al. (`arXiv:2408.03314`) study *extrinsic* BoN vs. revision. | **Naming fix:** Do *not* headline "hyperbolic frontier" alone (collides with 2025–2026 Poincaré-ball geometry papers like *LaPha*, *HyperGuide*). Call it the **Multiplicative Iso-Budget Frontier ($N_{\text{eff}} \cdot c \approx \text{const}$)** (whose contour is a rectangular hyperbola). |
| **3. Intrinsic within-trace Optimizer's Curse (`recall@trace >> accuracy`)** | **Partially Scooped** *(highest risk)* | Caldarella et al. (June 2026, `arXiv:2606.02835`, *Thinking Past the Answer*) already report `recall@trace >> accuracy`; Stroebl et al. (`arXiv:2411.17501`) & Hu & Tang (`arXiv:2610.09239`) apply Optimizer's Curse to *extrinsic* resampling/loops. | Anchor novelty specifically on the **endogenous, budget-coupled mechanism** in combinatorial optimization: under fixed $T_{\max}$, expanding candidates $M$ starves per-candidate simulation depth ($T_{\max}/M < c$), **causing** self-scoring variance $\sigma^2(c)$ to rise and triggering Smith–Winkler over-selection inside one CoT trace. Cite all three explicitly. |
| **4. Unifying ETR / Mental Models with RASP-L / CoT-RASP** | **Novel** | Richardson et al. (ICLR 2026, `arXiv:2506.11128`) show ETR fallacy alignment in LLMs; Kargupta et al. (`arXiv:2511.16660`) is purely conceptual. | Keep the bridge **predictive, not philosophical**: derive both ETR focal-world collapse ($c_{\text{worlds}}$) and combinatorial width/depth cliffs from the same bounded-resource parameters $(L, W, T_{\max}, \varepsilon)$. |

---

## 2. Engineering Work Needed for Evals

### Already Built (PR #1 & PR #2, 19/19 tests passing)
- [x] **Match-$k$ over $\mathbb{F}_q^m$** (`generation/tasks/match_k/`): constructive unique-solution generator for $k \in \{2,3,4,5\}$, planted $(m-1)/m$ near-sets, Set & vector skins, exact scoring (`exact_match`, `fell_for_near_set`).
- [x] **Sequential-Depth Control** (`generation/tasks/sequential_depth/`): $S_5$ ($\mathsf{NC}^1$) & $\mathbb{Z}_5$ ($\mathsf{TC}^0$) with $k=1$ output.
- [x] **Exact Hypergraph Subset Selection** (`generation/tasks/hypergraph_selection/`): $d \in \{1,2,3\}$, controllable frustration, exhaustive $f^*, f_{\text{greedy}}, \rho_{\text{greedy}}$ solver.
- [x] **Dissociation Analyzer** (`evaluation/analyze_dissociation.py`): JDI, $\Delta\text{JDI}$, token-scaling slopes, 4-panel plots.

### Remaining Engineering Work (Est. ~3–5 Focused Days)
1. **Complex-Eval Selection Engine (`generation/tasks/transform_portfolio/`) — Priority 1 (1.5 days)**
   - **One unified exact-solvable mathematical engine** with **two surface skins**:
     - *Primary Flagship Skin:* **Tiny Python Transform Portfolio** — choose $k$ of $n$ short 3-line pure-Python state transforms $g_1, \dots, g_n$ to maximize final output across $c_{\text{worlds}}$ test inputs (zero unfamiliar-rule confound; immediately relevant to coding agents).
     - *Secondary Robustness Transfer Skin:* **Chemical Reaction Network** — isomorphic non-CS surface rendering (reagents + sequential reaction steps + temperature/catalyst conditions) on a compact matched slice to prove the frontier is **domain-invariant** rather than Python-specific.
   - Orthogonal knobs:
     - Selection frustration ($\Delta_{\text{greedy}} > 0$ via planted synergistic compositions whose individual functions hurt or score poorly alone),
     - Evaluation depth $c_{\text{depth}} \in \{1, 2, 4, 8\}$ (sequential composition / loop steps),
     - Alternative worlds $c_{\text{worlds}} \in \{1, 2, 4\}$ (evaluate candidate $S$ across $W_{\text{alt}}$ test inputs / reaction conditions — min or mean score).
   - Exhaustive exact solver over $\binom{n}{k}$ (for $n \le 12, k \le 4$: $\le 495$ portfolios $\implies$ exact $f^*, f_{\text{greedy}}, \rho_{\text{greedy}}$ in <50 ms).
   - **Tool-Offloaded Verification Intervention (`c -> 1`):** Give the exact same model at the exact same token budget access to a 1-line exact evaluator tool `eval_candidate(S)` returning exact $f(S)$, testing whether offloading $c$ shifts the collapsed $(N_{\text{eff}}, c)$ quadrant straight into the solvable $(N_{\text{eff}}, 1)$ regime and recovers accuracy toward `recall@trace`.
   - **CoT Trace Auditor** (`evaluation/trace_audit.py`): extracts candidate sets $\{S_1, \dots, S_M\}$ mentioned in raw `<think>` traces, model's self-computed scores $\{\hat{f}(S_i)\}$, true scores $\{f(S_i)\}$, `recall@trace`, per-candidate token allocation $T_{\text{used}}/M$, per-candidate MAE $|\hat{f}(S_i)-f(S_i)|$, and post-decision surprise $\hat{f}(\hat{S}) - f(\hat{S})$.
2. **Backtrack-Stratified Zebra Generator (`generation/tasks/zebra/`) — Priority 2 (1 day)**
   - Generate unique-solution grids at **fixed** $(N, M, \text{num\_clues})$ (e.g., $4 \times 4$ and $5 \times 5$).
   - Run a deterministic **AC-3 + unit-propagation + DPLL/CP solver** (using `z3-solver` or pure-Python exact AC-3 + backtracking) to record:
     - `ac3_solvable` (`backtracks == 0`) + exact propagation depth $D$,
     - `min_backtracks` ($B \in \{0, 1, 2, 3+\}$) and first-fork branching factor ($c_{\text{worlds}}$).
   - Balance sample counts strictly *within* each fixed $(N, M)$ cell across $B = 0$ vs $B = 1$ vs $B \ge 2$ with matched clue counts and prompt lengths.
3. **Explicit Thinking-Budget Runner & Legacy Cleanup — Priority 3 (0.5–1 day)**
   - Deprecate `percent_chain_of_thought` in `generation/tasks/dinner_party/dinner_party.py`.
   - Extend `evaluation/run_jstr_suite.sh` (or write a clean async Python runner `evaluation/run_budget_sweep.py`) supporting explicit thinking budgets:
     - Direct (`think_through=0`, `max_tokens=64`),
     - Explicit budgets $T_{\max} \in \{256, 1024, 4096, 8192\}$ via API reasoning controls (`reasoning_effort` / `budget_tokens` / Qwen3 thinking cap).
4. **Depth-vs-Width Architecture Ablation Harness — Priority 4 (0.5 day)**
   - vLLM / HuggingFace runner on RunPod (single A100/L40S) for:
     - **Iso-parameter 2× Depth vs. Width pair:** `nvidia/Llama-3.1-Minitron-4B-Depth-Base` (`16L × 4096d`, 4B) vs. `nvidia/Llama-3.1-Minitron-4B-Width-Base` (`32L × 3072d`, 4B) with 0-shot direct + 2-shot CoT prompting (and optional matched lightweight CoT SFT if base CoT formatting is noisy).
     - **Iso-depth Width control (native thinking):** `Qwen/Qwen3-4B` (`36L × 2560d`) vs. `Qwen/Qwen3-8B` (`36L × 4096d`).
     - **Optional Diffusion LLM comparison:** `GSAI-ML/LLaDA-8B-Instruct` (parallel refinement vs. autoregressive).

---

## 3. Evaluation Matrix & Cost Estimates

### Tier 1: Fast Pilot (Validate All Core Shapes Before Scaling) — **~\$55–\$90 total**
- **Models (4):**
  - Open-weight raw-trace thinking models (RunPod): `Qwen/Qwen3-4B` (36L×2560d) and `Qwen/Qwen3-8B` (36L×4096d, iso-depth width pair + full `<think>` traces).
  - Frontier API controllable-budget models: **Gemini 2.5 Flash** (`thinking_budget` = `0, 512, 2048`) and **Claude Sonnet** (`budget_tokens` = `1024, 4096`, visible thinking traces).
  - `Minitron-4B` Depth vs. Width pair on RunPod (ONLY on $T=0$ single-pass tests).
- **Tasks & Counts (~1,400 prompts per model):**
  - **Python Transform Portfolio 2D grid:** 4 frustration/breadth levels × 4 eval depths $c_{\text{depth}} \in \{1,2,4,8\}$ × 20 instances = **320** (+ 120 for $c_{\text{worlds}} \in \{1,2,4\}$ + 120 **Tool-Offload `c->1`** paired ablation + 120 **Chemical Reaction Network** transfer slice) = **680 prompts**.
  - **Iso-grid Zebra:** $4 \times 4$ & $5 \times 5$ × (`B=0`, `B=1`, `B>=2`) × 30 instances = **180 prompts**.
  - **Match-$k$:** $k \in \{2,3,4\}$ × `near_sets` $\in \{0,3\}$ × 30 instances × (`direct`, `CoT`) = **360 prompts**.
  - **$S_5$ vs. $\mathbb{Z}_5$ control:** $L \in \{4,8,16,32\}$ × 2 groups × 15 instances × (`direct`, `CoT`) = **240 prompts**.
- **Estimated Pilot Cost:**
  - Frontier APIs (Gemini 2.5 Flash + Claude Sonnet pilot slice): **~\$30–\$55**.
  - RunPod 1× L40S/A100 (48–80GB, ~\$1.20–\$2.00/hr) for Qwen3-4B/8B + Minitron-4B $T=0$ (~12–16 GPU-hrs): **~\$25–\$35**.
  - **Go/No-Go Gate:** Proceed to Tier 2 only if at least 2 of (a) 2D multiplicative frontier ($N_{\text{eff}}\cdot c$) + Tool-Offload shift, (b) endogenous within-trace Optimizer's Curse (`|e_i|` rising as $T_{\text{used}}/M$ drops), or (c) iso-grid Zebra split clearly emerge.

### Tier 2: Full Scaled Paper Matrix (Re-Calibrated From Real \$2.88 Pilot Pricing!) — **~\$80–\$135 total**
Our 7-regime pilot (1,498 evaluations) actually cost only **\$2.88** on OpenRouter—far cheaper than initial estimates (`qwen3.7-flash` \$0.14/run, `claude-haiku-5.5` \$0.19/run, `gemini-2.5-flash-lite` \$0.32/run, `claude-sonnet-5.5` \$2.27/run).

- **Scaled Suite (`build_scaled_suite`, ~530 prompts per run):**
  - Transform Portfolio (`n=8,k=3`; `n=10,k=4`; `n=12,k=4`) × (`nonlinear mod`, `frust`) × `c_depth ∈ {1,2,4,8}` + `c_worlds ∈ {2,4}` + paired Tool-Offload (`c->1`, explicit 12-call budget) + paired Chemistry transfer: **~290 prompts**.
  - Fixed-Grid Zebra: **4×4** (11 clues), **5×5** (19 clues), **6×6** (28 clues) × (`B=0`, `B>=1`) × 12 instances: **72 prompts**.
  - Match-$k$: `k ∈ {2, 3, 4, 5}` × 12 instances: **48 prompts**.
  - Sequential Depth ($S_5$ vs $\mathbb{Z}_5$): `L ∈ {4, 12, 24, 48}` × 12 instances: **96 prompts**.
- **Full Model × Budget Matrix (~16–18 runs total, ~9,000 evaluations):**
  - *4-Point Budget Sweep (`direct`, `B=512`, `B=2048`, `B=8192`) on 3 fast/mid-tier thinkers:* `qwen/qwen3.7-flash` (~\$2), `google/gemini-2.5-flash-lite` (~\$4), `anthropic/claude-haiku-5.5` (~\$5).
  - *Frontier Flagships (`B=2048` and `B=8192`):* `anthropic/claude-sonnet-5.5` (~\$25–\$35), `google/gemini-2.5-pro` (~\$20–\$30), plus optional `deepseek/deepseek-r1-0528` (~\$8).
  - *RunPod H5 Architecture Ablation (1× L40S/A100, ~6–8 hrs @ \$1.50–\$2.20/hr):* `Llama-3.1-Minitron-4B-Depth-Base` (`16L×4096d`) vs `Width-Base` (`32L×3072d`) + `Qwen/Qwen3-4B` (`36L×2560d`) vs `Qwen3-8B` (`36L×4096d`) + optional `LLaDA-8B-Instruct`: **~\$12–\$20**.
- **Re-Calibrated Total Full Paper Cost:** **~\$65–\$115 API** + **~\$12–\$20 RunPod** = **~\$80–\$135 total**.

---

## 4. Pre-Registered Hypotheses & Result-Shape Interpretation Matrix

Instead of committing to one hoped-for outcome, we pre-register **5 quantitative hypotheses** and specify how each plausible empirical shape updates the theory:

### H1 — Multiplicative Iso-Budget Frontier (Autobattler / Multi-Round Dinner Party)
- **Metric:** 2D surface of $\rho_{\text{greedy}}(N_{\text{eff}}, c)$ and CoT tokens used $T_{\text{used}}(N_{\text{eff}}, c)$ across $(d/\Delta_{\text{greedy}}) \times (c_{\text{depth}}, c_{\text{worlds}})$. Fit logistic accuracy / $\rho_{\text{greedy}}$ against multiplicative ($N_{\text{eff}} \cdot c$) vs. additive ($N_{\text{eff}} + c$) predictors (AIC / BIC / $R^2$).
- **Shape A (Expected — Rectangular Hyperbola):** High performance at (high $N_{\text{eff}}$, $c=1$) and ($N_{\text{eff}}=1$, high $c$), collapse in the moderate-$N_{\text{eff}}$ / moderate-$c$ quadrant; multiplicative model beats additive by $\Delta\text{BIC} > 10$. $\to$ **Confirms Proposition 2.**
- **Shape B (Additive / Diagonal Frontier):** Model fails along $N_{\text{eff}} + c \approx \text{const}$ rather than $N_{\text{eff}} \cdot c$. $\to$ **Falsifies naive serial-rollout model**; implies the model uses a learned *amortized/parallel* heuristic to evaluate multiple candidates simultaneously without rolling each one out serially.
- **Shape C (Evaluation-Dominated Horizontal Cliff):** Model fails purely once $c > c^*$ regardless of $N_{\text{eff}}$. $\to$ Indicates per-candidate simulation error $\varepsilon(c)$ dominates before search breadth binds; tighten $c$ range and test with external simulator ablation.

### H2 — Endogenous Within-Trace Optimizer's Curse (Autobattler / Dinner Party Trace Audit)
- **Metric:** Parse candidate count $M$, per-candidate tokens $\tau = T_{\text{used}}/M$, self-score error $e_i = \hat{f}(S_i) - f(S_i)$, `recall@trace` ($S^* \in \{S_1,\dots,S_M\}$), and post-decision surprise $\Delta_{\text{surprise}} = \hat{f}(\hat{S}) - f(\hat{S})$.
- **Shape A (Expected — Endogenous Curse):** At fixed $T_{\max}$, higher $M$ lowers $\tau$, increases $|e_i|$, produces $\mathbb{E}[\Delta_{\text{surprise}}] > 0$, `recall@trace >> accuracy`, and a **non-monotonic (inverted-U)** $\rho_{\text{greedy}}$ vs. $M$; plugging in an exact external verifier recovers accuracy to `recall@trace`. $\to$ **Confirms Proposition 3 & distinguishes our budget-coupled mechanism from Caldarella et al.'s generic drift.**
- **Shape B (Generic Drift / Caldarella-Style Only):** `recall@trace >> accuracy` holds, *but* $|e_i|$ does **not** correlate with $\tau = T_{\text{used}}/M$ and $\Delta_{\text{surprise}} \approx 0$. $\to$ Discarding is second-guessing/attention drift, not Optimizer's Curse; pivot focus to attention decay rather than Smith–Winkler noise selection.
- **Shape C (Generation-Bound):** `recall@trace ≈ accuracy` (whenever $S^*$ appears in the trace, the model picks it). $\to$ Failure is pure **search/proposal** (failing to escape greedy basins), not noisy selection; still a clean result supporting greedy collapse!

### H3 — Iso-Grid Zebra Propagation-vs-Branching Split
- **Metric:** Accuracy and CoT token slope strictly within fixed $4\times 4$ and $5\times 5$ grids (matched clue count & prompt length) across `backtracks = 0` ($B=0$) vs. $B=1$ vs. $B \ge 2$.
- **Shape A (Expected — Sharp Iso-Grid Split):** Within fixed $5\times 5$, $B=0$ accuracy stays high with linear token scaling in propagation depth $D$, while $B \ge 1$ drops sharply ($\ge 30$ pp gap) with super-linear tokens and focal-branch commitment errors. $\to$ **Cleanly decomposes ZebraLogic's cliff free of size/length confounds.**
- **Shape B (Smooth Decay Across Both $B=0$ and $B \ge 1$):** Deep $B=0$ puzzles fail just as steeply as $B \ge 1$ puzzles of equal total solver steps. $\to$ Serial step error $\varepsilon$ dominates over branching per se; reframes the Zebra cliff around *total serialized steps* $T^*$ rather than branching specifically.

### H4 — Structured Error Concentration Scales *Up* With Capability (Richardson 2026 Continuity)
- **Metric:** Fraction of all errors falling into the 4 predicted collapse buckets (Greedy, Near-Set, ETR Focal-World, Optimizer's Curse) vs. incoherent/random errors, regressed against overall model capability across model tiers.
- **Shape A (Expected — Positive Slope):** Stronger models eliminate formatting/incoherent errors, so the share of remaining errors matching the theoretically predicted collapse axis **increases** with capability. $\to$ **Directly generalizes Richardson et al. (ICLR 2026) from deductive logic to combinatorial search & simulation.**
- **Shape B (Flat or Negative Slope):** Stronger models reduce *both* random and structured errors proportionally (or make idiosyncratic late-trace slips). $\to$ Report honestly; emphasize the architectural cliff shapes (H1–H3) rather than inverse error-alignment scaling.

### H5 — Depth vs. Width Architectural Dissociation (`Minitron-4B` 16L×4096d vs. 32L×3072d; `Qwen3-4B/8B`)
- **Metric:** Direct (`T=0`) and 2-shot CoT performance of **Deep–Narrow (32L×3072d)** vs. **Shallow–Wide (16L×4096d)** on pure depth ($S_5$, `B=0` Zebra, high-$c_{\text{depth}}$ Autobattler) vs. pure width/arity (Match-$k$, `c_worlds`, static hypergraph).
- **Shape A (Expected — Double Dissociation at $T=0$):** Deep–Narrow outperforms Shallow–Wide on $c_{\text{depth}}$ ($S_5$ / shallow propagation), while Shallow–Wide matches or outperforms Deep–Narrow on Match-$k$ / static coupling (and CoT narrows the gap). $\to$ **Direct causal validation of RASP-L's $(L, W)$ separation in real 4B LLMs!**
- **Shape B (Depth Wins Everywhere):** 32L×3072d beats 16L×4096d on *both* depth and Match-$k$ (consistent with multi-layer attention simulating higher-order matching via sequential composition). $\to$ Still theoretically clean: shows transformers trade extra layers for effective interaction order (consistent with Sanford et al. 2024 log-depth MPC).
- **Shape C (Noise Floor on 4B Base):** Both Minitron base models score near chance on zero-shot puzzles. $\to$ Apply identical lightweight LoRA SFT (same 2k general CoT examples) to both checkpoints or shift the architecture test to synthetic small transformers trained on the exact organisms (classic RASP-L style).

### H6 — Tool-Offloaded Verification Intervention ($c \to 1$) & Domain Transfer
- **Metric:** On the collapsed upper-right quadrant of the Python Transform Portfolio (moderate/high $N_{\text{eff}}$ × high $c_{\text{depth}}$ or $c_{\text{worlds}}$), compare pure CoT against the exact same model at the exact same token budget given a 1-line `eval_candidate(S)` verifier tool (collapsing $c \to 1$). Also compare Python Transform Portfolio vs. matched Chemical Reaction Network skin.
- **Shape A (Expected — Causal Phase Shift & Skin Invariance):** Offloading $c \to 1$ eliminates the multiplicative cliff, pushes $\rho_{\text{greedy}}$ sharply upward toward `recall@trace`, and removes positive post-decision surprise $\Delta_{\text{surprise}} \to 0$; meanwhile the Chemical Reaction Network reproduces the same multiplicative frontier without Python syntax. $\to$ **Direct causal confirmation that $c$ (not candidate generation alone) drives the cliff, yielding an actionable design law for tool-using agents.**
- **Shape B (Tool-Offload Fails to Help):** Even with an exact `eval_candidate(S)` tool, accuracy stays low because the model fails to propose non-greedy candidates or wastes calls on minor tweaks. $\to$ Proves the bottleneck is **search-policy / proposal collapse ($N_{\text{eff}}$)** rather than evaluation noise ($c$)—an equally crisp, actionable negative finding for agent designers!
