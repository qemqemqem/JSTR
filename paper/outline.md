# Resource-Bounded CoT-RASP: The Multiplicative Breadth × Evaluation-Complexity Law Behind LLM Reasoning Cliffs

*(1-Page Formal Paper Outline — Full Execution Plan in [`paper/PLAN.md`](./PLAN.md), References in [`paper/references.md`](./references.md), Deliberately Deferred Ideas in [`paper/OUT_OF_SCOPE.md`](./OUT_OF_SCOPE.md))*

---

## 1. Abstract & Positioning

Prior work on LLM reasoning splits into two disconnected camps: theoretical expressivity results prove that unbounded Chain-of-Thought (CoT) makes transformers Turing-complete (*CoT C-RASP*, *Merrill & Sabharwal*), while empirical benchmarks (*ZebraLogic*, *The Illusion of Thinking*) document sharp accuracy cliffs as coarse puzzle size grows—without explaining *why* finite-budget models break where they do.

We bridge both camps with **Resource-Bounded CoT-RASP**, $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$: an iterated causal RASP-L/C-RASP machine with layer depth $L$, residual width $W$, CoT token budget $T_{\max}$, and per-step/shortcut error $\varepsilon$. Under the **Joint Selection Theory of Reasoning (JSTR)**, we factor combinatorial reasoning difficulty into **Effective Selection Breadth** ($N_{\text{eff}}$: coupled candidates surviving single-pass pruning) and **Single-Candidate Evaluation Complexity** ($c$), decomposing $c$ into three orthogonal axes:
- **$c_{\text{depth}}$ (Sequential Depth):** serial state transitions to evaluate one candidate (simulation ticks, code execution steps, $S_5$ composition, propagation chains).
- **$c_{\text{worlds}}$ (Alternative Worlds):** disjunctive branches or uncertain scenarios held open simultaneously (branching CSPs, multi-scenario evaluation, ETR disjunctive alternatives).
- **$c_{\text{arity}}$ (Local Coupling / Aggregation Width):** within-step interaction order $d$ and term count driving counting/arithmetic precision.

**Core Claim:** Under finite CoT budgets, exact search obeys a **multiplicative Breadth $\times$ Evaluation-Complexity law**: $T^* = \Theta(N_{\text{eff}} \cdot c_{\text{worlds}} \cdot \max(1, c_{\text{depth}}/L))$. This predicts **both where and how** frontier LLMs fail: (1) carving a **multiplicative iso-budget frontier** ($N_{\text{eff}} \cdot c \approx \text{const}$) in complex-evaluation domains where models fail at moderate breadth and moderate depth despite solving either axis alone; (2) triggering an **endogenous within-trace Optimizer's Curse** when exploring more candidates $M$ starves per-candidate verification ($T_{\max}/M < c$), inflating self-scoring noise so models reject an optimal candidate already present in their trace; (3) splitting fixed-size **Zebra grids** cleanly at the propagation-to-branching transition (`backtracks = 0` vs. `> 0`); and (4) concentrating stronger models' remaining errors into theoretically predicted collapse modes (generalizing *Richardson et al., ICLR 2026*). Offloading $c$ to an exact verifier collapses $c \to 1$ and shifts the frontier immediately—giving a concrete design law for test-time compute allocation in LLM agents.

---

## 2. Formal Framework: $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$

Let a task require finding $S^* = \arg\max_{S \in \mathcal{F}} f(S)$ (or a satisfying assignment $f(S)=1$). Define:
- **Effective Breadth $N_{\text{eff}}(n, k, d, \Delta_{\text{greedy}})$:** coupled candidates/branches surviving single-pass RASP-L pruning, where $\Delta_{\text{greedy}} = f^* - f_{\text{greedy}}$ measures frustration.
- **Evaluation Cost $C_{\text{eval}}(c_{\text{depth}}, c_{\text{worlds}}, c_{\text{arity}})$:** tokens required by an $(L, W)$-bounded RASP-L step machine to evaluate one candidate $S$ exactly.

### Three Formal Propositions
1. **Proposition 1 (Single-Pass RASP-L Boundary, $T=0$):** Fixed-$(L, W)$ RASP-L solves modular selection ($d=1$), pairwise matching ($k=2$), and propagation-only Zebra (`backtracks = 0`) of propagation depth $D \le O(L)$ (explicit RASP-L programs in Appendix A). It provably fails once **either** the **Width Wall** is crossed ($k \ge 3$ Match-$k$, $\Delta_{\text{greedy}} > 0$, `backtracks > 0`, or $c_{\text{worlds}} > W$) **or** the **Depth Wall** is crossed ($c_{\text{depth}} > L$).
2. **Proposition 2 (Multiplicative Token Scaling Under Exact CoT, $\varepsilon = 0$):** Serializing both search and single-candidate verification requires:
   $$T^* \;=\; \Theta\!\left(N_{\text{eff}} \;\times\; c_{\text{worlds}} \;\times\; \max\!\left(1,\, \frac{c_{\text{depth}}}{L}\right)\right)$$
   *Special cases:* linear $O(c_{\text{depth}})$ for $S_5$ and `backtracks=0` Zebra ($N_{\text{eff}} = c_{\text{worlds}} = 1$); $\Theta(\binom{n}{k-1})$ for Match-$k$ ($c=O(1)$); multiplicative blow-up when both breadth and evaluation depth/worlds grow (Python Transform Portfolio).
3. **Proposition 3 (Finite-Budget Cliffs & Heuristic Collapses, $\varepsilon > 0, T \le T_{\max}$):**
   - *Satisfaction cliff (Set, Zebra):* Serial step error $\varepsilon$ yields survival $(1-\varepsilon)^{T^*}$, causing an abrupt cliff near $T^* \sim 1/\varepsilon$—predicting `backtracks > 0` Zebra cliffs sharply earlier than `backtracks = 0` Zebra at **identical grid size $N \times M$**.
   - *Breadth–Depth Trade-off & Optimizer's Curse (Python Transform Portfolio):* Testing $M$ candidates within budget $T_{\max}$ allocates $T_{\max}/M$ tokens per candidate. Increasing $M$ forces shortcutting of $c_{\text{depth}}/c_{\text{worlds}}/c_{\text{arity}}$, injecting estimation noise $\hat{f}(S_i) = f(S_i) + \varepsilon_i$ so $\arg\max_i \hat{f}(S_i)$ suffers the **Optimizer's Curse** (Smith & Winkler, 2006)—selecting the largest upward error rather than $S^*$.

---

## 3. Four Non-Redundant Model Organisms

| Organism | Breadth ($N_{\text{eff}}$) | Eval Complexity ($c_{\text{depth}}, c_{\text{worlds}}, c_{\text{arity}}$) | Controlled Knobs & Exact Metrics |
| :--- | :--- | :--- | :--- |
| **1. Match-$k$ (Set = $k=3$)** | High ($\binom{n}{k-1}$) | $(1,\, 1,\, k)$ | $k \in \{2,3,4,5\}$, board size $n$, planted near-sets; `exact_match`, `fell_for_near_set` |
| **2. $S_5$ State Tracking ($k=1$)** | $1$ | $(L,\, 1,\, 2)$ | Depth $L \in \{2..32\}$, $S_5$ ($\mathsf{NC}^1$) vs. $\mathbb{Z}_5$ ($\mathsf{TC}^0$); `exact_match` |
| **3. Stratified Zebra** | $1$ vs. branching | $(D,\, B,\, 2)$ | Matched $N \times M$ & clue count, stratified by exact CP solver `backtracks = 0` vs. `> 0` |
| **4. Python Transform Portfolio** *(80% flagship + 20% isomorphic Chem Reaction transfer skin)* | High ($\Delta_{\text{greedy}} > 0$) | $(T_{\text{steps}},\, W_{\text{inputs}},\, d)$ | Frustration $\Delta_{\text{greedy}}$, eval depth $c_{\text{depth}}$, test inputs $c_{\text{worlds}}$; exact $\rho_{\text{greedy}}$, trace-parsed $|\hat{f}(S)-f(S)|$, & **Tool-Offload ($c \to 1$)** |

*Design choice for Organism 4:* Rather than diluting page and eval budgets across a large domain battery, we build **one exact-solvable state-transition engine** with **Tiny Python Transform Portfolio** as the primary flagship (zero unfamiliar-rule confound; directly natural for the Python verifier offload $c \to 1$) and an **isomorphic Chemical Reaction Network** on a compact transfer slice (~20%) to verify domain invariance outside code. Alternative domains and deferred extensions are tracked in [`paper/OUT_OF_SCOPE.md`](./OUT_OF_SCOPE.md).

---

## 4. Experimental Design & Falsifiable Predictions

- **Models / Regimes:**
  - *Open-weight thinking ladder (full raw `<think>` traces for trace parsing + exact budget caps):* `Qwen3-4B`, `Qwen3-8B` (strictly iso-depth 36L width control), and `Qwen3-32B`.
  - *Frontier API reasoning models with controllable budgets:* Gemini 2.5 Flash/Pro (`thinking_budget`, including `0` for direct), Claude Sonnet (`budget_tokens`), and OpenAI `o4-mini` (`reasoning_effort`).
  - *Architecture & decoding controls:* `Llama-3.1-Minitron-4B-Depth-Base` (16L×4096d) vs. `Width-Base` (32L×3072d) for $T=0$ single-pass depth-vs-width tests; optional `LLaDA-8B-Instruct` for parallel/diffusion comparison (*The Flexibility Trap*, Ni et al., ICML 2026).
- **Primary Diagnostics:**
  1. **2D Multiplicative Frontier & Tool-Offload Intervention:** Fit $\rho_{\text{greedy}}$ and $T_{\text{used}}$ against multiplicative ($N_{\text{eff}} \cdot c$) vs. additive ($N_{\text{eff}} + c$) models; verify that offloading $f(S)$ to an exact simulator ($c \to 1$) recovers accuracy toward `recall@trace`.
  2. **Within-Trace Optimizer's Curse Audit:** Parse candidate count $M$ and self-scores $\hat{f}(S_i)$ from raw `<think>` traces to test whether $|\hat{f}(S_i) - f(S_i)|$ scales inversely with per-candidate tokens $T_{\text{used}}/M$ and creates positive post-decision surprise $\mathbb{E}[\hat{f}(\hat{S}) - f(\hat{S})] > 0$.
  3. **Iso-Grid Zebra Split:** At *fixed* $N \times M$ and clue count, contrast `backtracks = 0` (linear token scaling, high accuracy) vs. `backtracks > 0` (super-linear blow-up, sharp cliff).
  4. **Structured Collapse Concentration & JDI:** Measure whether stronger models concentrate errors into the predicted collapse mode (Greedy, Near-Set, Focal-World, Optimizer's Curse) and compare Joint-vs-Depth Dissociation Index across decoding regimes.
- **What Would Falsify Our Theory:** (a) Additive ($N_{\text{eff}} + c$) beating multiplicative ($N_{\text{eff}} \cdot c$) on complex-eval tasks; (b) `recall@trace >> accuracy` with zero correlation between self-scoring error and per-candidate tokens $T_{\text{used}}/M$; (c) No accuracy/token-slope separation between `backtracks = 0` and `backtracks > 0` Zebra at matched $N \times M$.

---

## 5. Work Breakdown: Evals & Infrastructure Needed

### Done (Merged on `main`, 19/19 tests passing)
- [x] **Organism 1 — Match-$k$ / Set** (`generation/tasks/match_k/`): $k \in \{2..5\}$, planted near-sets, exact scoring.
- [x] **Organism 2 — $S_5$ / $\mathbb{Z}_5$ Sequential Depth** (`generation/tasks/sequential_depth/`): $k=1$ depth control.
- [x] **Static Hypergraph Core** (`generation/tasks/hypergraph_selection/`): $d \in \{1,2,3\}$, frustration, exact $f^*, f_{\text{greedy}}, \rho_{\text{greedy}}$.
- [x] **Dissociation Analyzer** (`evaluation/analyze_dissociation.py`): JDI, $\Delta\text{JDI}$, log-token scaling, 4-panel plots.

### To Build (See [`paper/PLAN.md`](./PLAN.md) for Costed Pilot & Preregistration)
- [ ] **Organism 4 — Python Transform Portfolio + Chemical Reaction Transfer Skin (`generation/tasks/transform_portfolio/`)**: one shared exact-solvable engine sweeping $(N_{\text{eff}}/\Delta_{\text{greedy}},\, c_{\text{depth}},\, c_{\text{worlds}})$ + **Tool-Offload (`c -> 1`) baseline**.
- [ ] **CoT Trace Auditor (`evaluation/trace_audit.py`)**: extracts candidate list $\{S_i\}$, self-scores $\hat{f}(S_i)$, `recall@trace`, per-candidate tokens $T_{\text{used}}/M$, and post-decision surprise from raw `<think>` traces.
- [ ] **Organism 3 — Fixed-Grid Backtrack-Stratified Zebra (`generation/tasks/zebra/`)**: exact AC-3 + DPLL/Z3 solver balancing `backtracks = 0` vs. `1` vs. `2+` at identical $(N, M, \text{num\_clues})$.
- [ ] **Explicit Thinking-Budget Runner (`evaluation/run_budget_sweep.py`)**: unified async sweep over $T_{\max}$ for Qwen3 (vLLM/RunPod), Gemini (`thinking_budget`), Claude (`budget_tokens`), OpenAI (`reasoning_effort`), plus `Minitron-4B` $T=0$ depth-vs-width check.
- [ ] **Theory Appendix**: 3 short explicit RASP-L programs ($d=1$, $k=2$, bounded-depth `backtracks=0` Zebra) + finite-budget proof sketches for Propositions 1–3.
