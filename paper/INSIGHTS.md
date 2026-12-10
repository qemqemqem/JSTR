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

## Insight 2 — Tool-Induced Cognitive Offloading (Headline Finding for Abstract & Discussion)
- **Target Section:** Abstract, Section 4.4, & Section 5 (Discussion)
- **Core Idea:** A natural reviewer objection is: *"Maybe weak models failed tool offload simply because they are bad at tool use?"* We must address this head-on with trace data: inspecting `gemini-2.5-flash-lite`'s raw tool logs revealed **12/12 syntactically valid JSON calls** with valid subset arguments—it was *not* failing tool syntax or API calling! Instead, the mere presence of an exact evaluator caused the model to **shut off internal analytical pruning** and substitute unpruned lexicographic brute-force (`['f1','f2','f3']`, `['f1','f2','f4']`, `['f1','f2','f5']`, ...), exhausting all 12 calls on `f1`-prefixed subsets while the true optimum (`{f2, f4, f6}` or `{f5, f6, f7}`) was never reached.
- **Contrast:** `claude-sonnet-5.5` analyzed the synergy structure first and used only 1–3 targeted tool calls to verify top hypotheses (100% accuracy); `claude-haiku-5.5 (direct)` jumped from **0% → 38%** using the exact same tool.
- **Literature Positioning (Is This Novel?):**
  - **Risko & Gilbert (2016, *Trends in Cognitive Sciences*)** coined *cognitive offloading* in human psychology (delegating internal mental work to external physical/digital tools).
  - Recent 2025–2026 papers study *humans* offloading to LLMs (MIT "Cognitive Debt", 2025; Yu et al. "Speedup Illusion"), LLMs trusting *corrupted/unreliable* tools (*Agents' Overreliance on Unreliable Tools*, Yang et al., arXiv:2609.05587), or LLMs calling tools when they already know a *fact* parametrically (*The Tool-Overuse Illusion*, arXiv:2604.19749).
  - **Our distinct contribution:** **Tool-Induced Cognitive Offloading in Combinatorial Search**—the tool is *100% exact and reliable*, and the task *cannot* be recalled from parametric memory, yet access to the tool degrades the model's *internal search policy* from analytical pruning to naive enumeration.
- **Methodological Check:** Explicitly stating the 12-call tool budget in the prompt (now fixed in `transform_portfolio.py`) lets us test whether budget awareness cures offloading or whether weaker models persist in lexicographic enumeration even when warned.

---

## Insight 3 — Theoretical `abstract_compute` vs. Measured `tokens_used` as a First-Class Observable
- **Target Section:** Section 2 (Early Equation), Section 4, & Appendix E
- **Core Idea:** Because we synthetically construct every task, we know the **exact abstract compute** required by a non-shortcuttable solver as a function of the task parameters:
  $$\text{abstract\_compute} = \text{num\_effective\_candidates} \times \text{num\_worlds} \times \text{serial\_steps\_per\_eval}$$
  Comparing measured `tokens_used` directly against theoretical `abstract_compute` gives us two huge advantages over accuracy-only benchmarks:
  1. **Future-proof signal even at 100% accuracy:** Accuracy saturates at 100% on smaller grids for frontier models, going flat. Realized `tokens_used` does *not* saturate and continues revealing the theoretical scaling law inside the 100%-accurate regime.
  2. **Quantitative compute-efficiency ratio (`tokens_used / abstract_compute`):** Measures both *under-thinking* (premature guessing / focal-world collapse) and *over-thinking* (thrashing / wasted tokens).
- **Pilot Evidence:** Even at 100% accuracy across the board:
  - `claude-sonnet-5.5` used **1.93× more tokens** on branching (`backtracks >= 1`) vs. propagation-only (`backtracks = 0`) 4×4 Zebra (`1,766` vs `915` tokens); `claude-haiku-5.5` used **1.73× more** (`2,469` vs `1,426`).
  - `claude-sonnet-5.5` used **6–8× more tokens** on frustrated Transform Portfolios (`1,247 → 1,725`) than modular (`~200` flat).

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

## Insight 8 — Candidate Practical Implications for Model Users & Model Builders (Parked Here Until Full Runs Confirm)
- **Target Section:** Section 5 (Discussion — held here in Insights until scaled data validates each claim)
- **For Model Users / Agent Designers:**
  1. **Diagnose candidate breadth vs. evaluation depth before buying more CoT tokens:** If a task fails because of *verification noise* (`optimal_in_trace >> exact_optimal`), offloading evaluation to a deterministic tool/code sandbox beats longer CoT. If it fails because of *proposal collapse* (greedy fixation), a verifier alone won't rescue it.
  2. **Consider pairing tools with strategic-pruning guidance and explicit call budgets:** Rather than assuming any model automatically uses tools strategically, test whether giving an explicit call budget or a brief "prune before calling" instruction prevents Tool-Induced Cognitive Offloading on smaller/faster models (not a blanket "never" rule—sometimes cheap brute-force is fine when the candidate space is smaller than the tool budget!).
  3. **Reserve explicit hypothesis-branching scaffolds for branching forks (`backtracks >= 1`):** Serial CoT already handles constraint propagation (`backtracks = 0`) cheaply; structured world-tracking prompts pay off specifically when propagation stalls.
- **For Model Builders (Post-Training / RLVR):**
  1. **Train calibrated candidate pruning + non-greedy proposal, not just longer CoT:** Longer traces without better proposal diversity waste tool calls and amplify the within-trace Optimizer's Curse.
  2. **Reward exact intermediate verification & early pruning:** Teach models to spend fewer, *exact* rollouts on high-synergy candidates instead of shallow, noisy scans across many candidates.
  3. **Stratify RLVR curricula by `backtrack_count` and `greedy_gap`, not just grid size:** Fixed-size `backtracks >= 1` puzzles isolate genuine branching skill far more cleanly than scaling grid dimensions.

---

## Insight 9 — Writing & Notation Style Rule (Clear CS Variable Names Over Dense Math Jargon)
- **Target Section:** Whole Paper (Drafting Principle)
- **Core Idea:** Write like a clear computer scientist rather than hiding concepts behind terse single-letter math symbols. Prefer descriptive, self-documenting names in prose and equations—e.g.:
  - `num_effective_candidates` instead of bare $N_{\text{eff}}$
  - `backtrack_count` (or "propagation-only vs. branching-required") instead of bare `B=0` / `B>=1`
  - `loop_cycles` / `serial_steps` instead of bare `c_depth`
  - `num_worlds` (or "number of initial test inputs") instead of bare `c_worlds`
  - `greedy_normalized_score` instead of bare $\rho_{\text{greedy}}$
  - `optimal_found_in_trace` instead of bare `Recall@Trace`
  - `tokens_used` instead of bare $T_{\text{used}}$
- Where compact symbols are helpful inside formal Appendix A proofs, define them explicitly alongside their readable CS names and keep a Glossary (Appendix C) during drafting.
