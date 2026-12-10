# Paper Insights Notebook (Working Collection for Final Draft)

*A curated scratchpad of crisp, paper-worthy insights discovered during design, theory building, and empirical pilot runs. Each insight records the core claim, empirical/theoretical anchor, target paper section, and open verification items.*

---

## Insight 1 — Two Distinct Failure Regimes Exposed by Tool-Offload (`Proposal` vs. `Verification`)
- **Target Section:** Section 4 (Tool-Offload H6) & Section 5 (Implications for Agent Builders)
- **Core Idea:** Handing an LLM an exact simulator (`eval_candidate`, collapsing $c \to 1$) does **not** universally fix combinatorial selection failures. It splits failures into two fundamentally different regimes:
  1. **Verification / Optimizer's Curse Bottleneck:** The model *does* generate the optimal set $S^*$ in its search (`Recall@Trace` is high), but mis-scores candidates under finite budget $T_{\max}$ and rejects $S^*$. **Fix:** Offload $c \to 1$ to an exact simulator / Python interpreter.
  2. **Proposal / Greedy-Basin Bottleneck:** The model never escapes tempting unary distractors to even *propose* the synergistic catalyst set $S^*$. Even a perfect exact oracle cannot save it if it never queries $S^*$. **Fix:** Structured search diversity / non-greedy candidate proposal (not better verifiers!).
- **Pilot Evidence:** On `claude-haiku-5.5 (direct)`, tool offload jumped accuracy **0% → 38%** (`rho_greedy`: `-1.04 → -0.51`). On `gemini-2.5-flash-lite (B=2048)`, the model made **12/12 valid tool calls** on 7/8 problems and stayed flat at **12.5% → 12.5%**.

---

## Insight 2 — Tool-Induced Cognitive Offloading (Lexicographic Brute-Force Trap)
- **Target Section:** Section 4.4 / Discussion (Why Small Models Fail With Tools)
- **Core Idea:** Small models aren't necessarily failing tool offload because of *tool syntax* errors. Inspecting `gemini-2.5-flash-lite`'s actual tool logs showed **12/12 syntactically valid calls**—but instead of analyzing the functions to prune the 56 candidates, the model **abandoned strategic reasoning** and lexicographically brute-forced `['f1','f2','f3']`, `['f1','f2','f4']`, `['f1','f2','f5']`, ..., burning all 12 calls on `f1`-prefixed subsets while $S^* = \{f2, f4, f6\}$ or $\{f5, f6, f7\}$ was never reached!
- **Contrast:** `claude-sonnet-5.5` analyzed the synergy structure first and used only 1–3 targeted tool calls to verify top hypotheses (100% accuracy).
- **Methodological Lesson:** Always state the exact tool-call budget explicitly in the prompt (now fixed in `transform_portfolio.py`), and measure *tool-call efficiency* (whether queried sets beat random/lexicographic enumeration) to separate "uninformed brute-force" from true proposal collapse.

---

## Insight 3 — Token Cost $T_{\text{used}}$ Is a Continuous, Future-Proof Observable of $\text{CoT-RASP}$ Complexity
- **Target Section:** Section 2 & Section 4 (Headline Framing)
- **Core Idea:** Accuracy cliffs are a *moving target*—as models get stronger, 4×4 Zebra and $n=8, k=3$ Transform Portfolio saturate at 100%. Yet **CoT token usage $T_{\text{used}}$ does not saturate** and reveals the exact theoretical complexity laws even inside the 100%-accurate regime!
- **Pilot Evidence:** Even at 100% accuracy across the board:
  - `claude-sonnet-5.5` used **1.93× more tokens** on `B>=1` vs `B=0` 4×4 Zebra (`1,766` vs `915` tokens); `claude-haiku-5.5` used **1.73× more** (`2,469` vs `1,426`).
  - `claude-sonnet-5.5` used **6–8× more tokens** on frustrated Transform Portfolios (`1,247 → 1,725`) than modular (`~200` flat).
- **Framing Payoff:** Reporting **both** token-cost scaling (in the solvable interior) and accuracy cliffs (at the finite-budget boundary $T_{\max} < T^*$) makes our laws invariant to future model scaling.

---

## Insight 4 — Empirical Confirmation of the Set ($k=3$) Pair-Lookup Collapse AND the $k=4$ Brick Wall
- **Target Section:** Section 4.2 (Match-$k$ Width Wall)
- **Core Idea:** Critics rightly note that 12-card Set ($k=3$) has an $O(n^2)$ CoT shortcut ("pick a pair, look up the forced third card"—only 66 pairs). Our Match-$k$ generalization empirically catches **both** halves of that theoretical story in one curve:
  - **Without CoT ($T=0$):** Every model collapses right at the Sanford–Hsu–Telgarsky **$k=2 \to k=3$ width wall** (`haiku`: 60%→10%→0%; `qwen3.7`: 30%→0%→0%; `flash-lite`: 20%→0%→0%).
  - **With CoT ($B=2048$):** `qwen3.7-flash` **discovers the $k=3$ pair-lookup shortcut** (jumping from 0% direct to **90% CoT** on Set!)—and then immediately hits a **90% → 0% brick wall at $k=4$**, where the $\binom{n}{k-1}$ shortcut explodes from 66 to 220!

---

## Insight 5 — Iso-Grid Zebra Splits ZebraLogic's "Curse of Complexity" Free of Size/Length Confounds
- **Target Section:** Section 1 & Section 4.1 (H3 Headline Result)
- **Core Idea:** Prior work (ZebraLogic, Lin et al. 2025; Shojaee et al. 2025) confounded search-space size $(N!)^M$, clue count, and output length with logical branching (as critiqued by Varela et al. 2025). Holding **4×4 grid size, 11–12 clues, and JSON output length strictly constant**, splitting strictly on AC-3 `backtracks = 0` vs `backtracks >= 1` produces a massive cliff across every single model family:
  - `flash-lite`: **50% → 0%** (cell 57% → 19%)
  - `qwen3.7-flash`: **92% → 58%** + **1.82× tokens**
  - `haiku-5.5` / `sonnet-5.5`: **1.73× / 1.93× token jump** (ready for 5×5 / 6×6 accuracy cliffs in the scaled sweep!)

---

## Insight 6 — The Analytical-Shortcut Trap in Benchmark Design
- **Target Section:** Section 3.4 (Benchmark Design Methodology)
- **Core Idea:** In our pilot, the zero-frustration (`frust=0`) Transform Portfolio used linear functions (`x += dx`), allowing models to fold $c_{\text{depth}} = 8$ analytically into $x_0 + 8 \sum dx_i$ (using ~200 flat tokens across $d=1..8$!). That broke the top-left corner of the 2D $(N_{\text{eff}}, c)$ grid and biased BIC toward additive.
- **General Lesson for Reasoning Evals:** Whenever a benchmark varies depth $c_{\text{depth}}$, verify that the underlying state transition is **non-commutative / nonlinear** (no closed-form $O(1)$ shortcut like `dx * c_depth` or abelian $\mathbb{Z}_5$ modular sums). Fixed via parity-dependent `osc` transforms in `transform_portfolio.py`.

---

## Insight 7 — Huge `Recall@Trace >> Exact` Gap (Up to 60% → 25%) Even Before Budget Exhaustion
- **Target Section:** Section 4.3 (H2 Within-Trace Optimizer's Curse)
- **Core Idea:** Once LaTeX subscript parsing (`$f_1, f_2, f_3$`) was fixed in `trace_audit.py`, `qwen3.7-flash (B=2048)` actually generated the exact global optimum $S^*$ inside its `<think>` trace on **60%** of frustrated problems—yet only output $S^*$ on **25%**! (`gemini-2.5-flash-lite`: **35% → 22%**.) More than half of Qwen 3.7's failures on frustrated optimization are *not* failure to discover $S^*$; they are **selection failures over noisy within-trace evaluations**.

---

## Insight 8 — Practical Playbook for Model Users & Model Builders
- **Target Section:** Section 5 (Actionable Implications)
- **For Model Users / Agent Designers:**
  1. **Diagnose before scaling thinking tokens:** If a task has *both* non-trivial candidate breadth ($N_{\text{eff}}$) and multi-step evaluation ($c$), throwing more pure CoT tokens hits a steep multiplicative wall ($N_{\text{eff}} \cdot c$).
  2. **Offload $c$ to deterministic tools (code/simulators)—*with* explicit strategic-pruning prompts & call budgets:** Offloading $c \to 1$ dramatically helps strong models and direct modes, but small models need explicit instructions *not* to lexicographically brute-force the tool!
  3. **Watch for `B>=1` branching forks:** When constraint propagation stalls, prompt models to explicitly name and track alternative worlds (mitigating ETR focal-world collapse) rather than letting them commit silently to the first salient branch.
- **For Model Builders (Post-Training / RLVR):**
  1. **Train calibrated candidate pruning + non-greedy proposal, not just longer CoT:** Longer traces without better proposal diversity waste tool calls and amplify the within-trace Optimizer's Curse.
  2. **Reward exact intermediate verification & early pruning:** Teach models to spend fewer, *exact* rollouts on high-synergy candidates instead of shallow, noisy scans across many candidates.
  3. **Stratify RLVR curricula by `backtracks` and $\Delta_{\text{greedy}}$, not just grid size:** Fixed-size `B>=1` puzzles isolate genuine branching skill far more cleanly than scaling grid dimensions.
