# Paper Insights & Possibilities Notebook

*Working notebook organized along the **Analysis Ladder**:*
- **Level 1:** Surface-level observations (what does the data show?)
- **Level 2:** Patterns in the data *(current focus of `paper/paper_draft.html`)*
- **Level 3:** Patterns in the patterns *(parked below until scaled data confirms)*
- **Level 4:** Deeper mechanistic theorizing *(parked below — do NOT commit to in `paper_draft.html` yet)*

---

## Part 1 — Level 2 Patterns Currently Visible in the Data

### From the 616-Eval Single-Model Study (`qwen/qwen4-35b-a3b`, Redesigned 3-Knob Python Task, $1.02 Spend, 0 Errors)
1. **`eval_steps_per_input` Dominates `C(n, k)` in Token Scaling & Accuracy Collapse (Highly Statistically Significant):**
   - Log-log fit over `N = 118` non-truncated Core Grid rows: `tokens_used ∝ C(n, k)^0.113 × mean_executed_ops^0.962` (`R² = 0.652`).
   - **Bootstrap 95% CIs (5,000 resamples):** `b_C = 0.113 [0.064, 0.166]`, `b_ops = 0.962 [0.819, 1.107]`; ratio `b_ops / b_C = 8.51× [5.48×, 15.35×]`; difference `b_ops - b_C = 0.849 [0.692, 1.005]` (**`p < 0.0002`**).
   - **Open follow-up (Keenan):** How does `b_ops / b_C` change as problems become more greedy-unfriendly? (Preliminary median split within filtered Block 1: `b_ops = 0.88` on less greedy-unfriendly vs. `1.03` on more greedy-unfriendly; test across wider `seq_greedy_pct` bins + intermediate `steps = 1, 2, 3, 4, 6`!)
   - Multiplying `C(n, k)` by 36× (`56 → 2,002`) at `steps = 1` keeps exact accuracy at `83%–100%` (`92%` at `C = 2,002`, only `4,739` tokens), whereas scaling `steps = 1 → 4` at `C = 2,002` crashes accuracy `92% → 8%` as 11/12 blow past the 20,000-token ceiling.
2. **Exact Evaluator Tool *Suggests* Lower Exact Accuracy on Larger `C(n, k)` via Early Stopping / Local Hill-Climbing (Directional — Needs Higher N for Significance):**
   - On 36 paired tasks (`C ∈ {210, 495, 2,002}`, `steps = 2`), exact accuracy fell from **81% (No-Tool)** to **67% (`cap12`)** and **75% (`unbounded`)** (both-parsed `n = 33`: **87.9% → 69.7%** under `cap12`; at `C = 2,002`: **75% → 50%** under `cap12` and **58%** under `unbounded`).
   - **Exact Statistical Significance (Two-Sided Exact McNemar Test on `n = 36`):**
     - All 36 (`No-Tool` vs. `cap12`): `29/36` vs `24/36`, discordant `7 vs 2` → **`p = 0.180`** (underpowered: only 26% power at `n = 36`).
     - Both-parsed `n = 33` (`No-Tool` vs. `cap12`): `29/33` vs `23/33`, discordant `7 vs 1` → **`p = 0.070`** (borderline!).
     - All 36 (`No-Tool` vs. `unbounded`): discordant `7 vs 5` → **`p = 0.774`** (both-parsed tied `25/29` vs `25/29`, `p = 1.000`).
     - **Power analysis for follow-up:** To hit **85%–92% power at `p < 0.05`** (and ~80% power at `p < 0.01`), run **`N = 125–150` paired trials** focused on `C = 495` and `C = 2,002` (costs only ~\$1.00 on `qwen4-35b-a3b`).
   - Inspecting paired logs shows the mechanism: unlike weak models that brute-force alphabetically, `qwen4-35b-a3b` queries 1–8 local neighbors of a strong-looking subset (e.g., score `20` vs. true opt `24`, or `46` vs. `54`) and **stops thinking early** with far fewer tokens than No-Tool, settling for a ~98th–99.9th percentile local optimum.
3. **Smooth Own-Trace Anytime Climb & Model-Dependent Budget Obedience:**
   - Silent prefix truncation climbs smoothly `0% → 3% → 11% → 19% → 42% → 75%` exact (`0.61 → 0.97` pct by `T = 8,000`), with almost zero overthinking regression (only 2/31 ever-exact tasks lost exactness later).
   - Warning `qwen4-35b-a3b` upfront of a `T`-token budget gives a small bump at very tight `T = 500` (`0.667` vs. `0.530` pct), but **0% self-finished** at `T ≤ 2,000` (only `14%` at `T = 4,000`), and accuracy did not beat silent truncation at `T = 1,000–4,000`.
   - **Note (Keenan):** Weak budget obedience may be training-specific to Qwen 4 — frontier models trained explicitly for token budgeting (e.g., Gemini Neon, Opus 5.5) may show a much sharper informed-vs-silent separation.
4. **Non-Greedy Search Confirmed (Appendix A):**
   - On 40 unfiltered random `(10, 4, s=2)` tasks, `qwen4-35b-a3b` accuracy did *not* decline with `num_greedy_overrides` (`73%` at `0` → `89%` at `1` → `93%` at `2` → `100%` at `3–4`).

### Earlier Prototype Pilot Observations (Prior 214-Prompt Suite, Archived for Reference)

1. **Scratchpad-vs-Final-Answer Gap (Python Task):**
   - On synergy-coupled ("frustrated") Python tasks, `qwen3.7-flash` wrote down the true optimal 3-function subset inside its thinking trace on **60%** of problems, yet submitted it as its final answer only **25%** of the time (`gemini-2.5-flash-lite`: **35% → 22%**).
2. **Exact Evaluator Tool Helps One Regime, Fails Another:**
   - Giving models a 12-call `eval_candidate` tool jumped `claude-haiku-5.5 (direct)` from **0% → 38%**, while `gemini-2.5-flash-lite (CoT)` stayed flat at **12% → 12%**.
   - **Raw trace observation (addresses reviewer question: "Are small models just bad at tool syntax?"):** `gemini-2.5-flash-lite` produced **12/12 syntactically valid JSON calls**, but enumerated subsets alphabetically (`['f1','f2','f3']`, `['f1','f2','f4']`, `['f1','f2','f5']`, ...) until hitting the 12-call cap. `claude-sonnet-5.5` made 1–3 targeted calls (100% accuracy).
3. **Token Spend Rises Sharply Even at 100% Accuracy:**
   - Even when `claude-sonnet-5.5` scored 100% on both regimes, it spent **6–8× more tokens** on synergy-coupled Python tasks (`1,247–1,725` vs. `195–222` on modular controls) and **1.73×–1.93× more tokens** on branching (`backtracks >= 1`) vs. no-guess (`backtracks = 0`) 4×4 Zebra puzzles.
   - Comparing measured `tokens_used` against each synthetic task's theoretical `abstract_compute` gives continuous signal even after accuracy hits 100%.
4. **Card-Matching Cliff (Pairs → Triples → Quadruples) vs. Flat Single-Symbol Tracking:**
   - Without CoT (`direct`), all three tested models collapsed at pairs→triples (`k=2→3`: Haiku 60%→10%, Qwen 3.7 30%→0%, Flash-Lite 20%→0%).
   - With CoT, `qwen3.7-flash` solved 90% of triples (`k=3`) and dropped to **0%** at quadruples (`k=4`), while holding **90%–100%** on 24-step single-symbol permutation tracking (`S_5`).
5. **Methodological Catch — The Analytical-Shortcut Trap:**
   - Linear modular Python controls (`x += dx`) allowed models to fold `loop_cycles = 8` algebraically in ~200 flat tokens instead of simulating. Replaced with nonlinear parity-branching `osc` transforms (`greedy_gap == 0.0`).
   - Also note: `TransformPortfolioTask.generate()` currently uses planted `prime`/`catalyst`/`hazard` templates and asymmetric World 1 vs. World 2+ sampling—needs explicit design review before full-scale runs.

---

## Part 2 — Possibilities & Theoretical Mechanisms (Level 3–4 — Parked Until Data Supports Them)

> **Rule:** None of the hypotheses or terms below belong as settled claims in `paper_draft.html` until scaled empirical patterns justify moving up the Analysis Ladder.

### Possibility A — Unifying Hypothesis: "Thinking Through the Eval Function Teaches You How to Search" & Tool-Induced Cognitive Weakening
- **Unifying Mechanistic Hypothesis (Keenan):** Why is `tokens_used` almost independent of `C(n, k)` (`b_C = 0.11`) yet linear in `eval_steps` (`b_ops = 0.96`), AND why might an exact black-box evaluator tool *lower* exact accuracy?
  - **Core idea:** When a model thinks carefully through the evaluation functions without a tool, it spots structural patterns (which functions prime which state flags, which conditions interlock) that let it prune 2,002 subsets down to a handful of global contenders. Handing the model a black-box `eval_candidate` tool lets it skip that deep structural reading—replacing global pattern spotting with shallow local hill-climbing and premature satisficing!
- **Big-Picture Question:** *"When is it good or bad for an LLM to use tools?"* Can we replicate at statistical significance (`N = 125–150` paired trials, `p < 0.01`) regimes where a model **scores higher without tools than when an exact tool is available**?
- **Why it could be big (if replicated on scaled runs):**
  - Distinct from human cognitive offloading (Risko & Gilbert, 2016, *Trends in Cognitive Sciences*), LLM overreliance on *corrupted* tools (Yang et al., arXiv:2609.05587, 2026), and calling tools for known *parametric facts* (*The Tool-Overuse Illusion*, arXiv:2604.19749, 2026).
  - Here the tool is 100% reliable and the answer isn't in parametric memory—yet tool access still degrades strategic pruning.
- **What data we need before claiming it:** Test whether explicitly warning models of the 12-call budget (now in prompt) cures alphabetical brute-forcing, measure tool-call efficiency across multiple small/mid/large models, and check whether non-tool CoT actually explores better candidates than tool-assisted CoT on the same instances.

### Possibility B — Two Failure Regimes: "Proposal-Limited" vs. "Verification-Limited"
- **Idea:** Combinatorial selection failures may split cleanly into (1) **Verification-Limited** (model considers the optimal set in CoT but mis-scores it → rescued by exact tool offload) vs. (2) **Proposal-Limited** (model never escapes greedy distractors to even propose the optimal set → exact tool cannot rescue it).
- **Status:** Promising pattern in pilot (`Haiku direct` 0%→38% vs. `Flash-Lite CoT` 12%→12%); needs larger paired sample + tool-call efficiency metrics to confirm.

### Possibility C — Endogenous Within-Trace Optimizer's Curse
- **Idea:** Evaluating `M` candidates inside a fixed token budget `T_max` leaves `T_max / M` tokens per candidate; when mental scoring noise grows, picking `argmax` over noisy self-scores triggers Smith & Winkler's (2006) Optimizer's Curse inside a single CoT trace, explaining why `optimal_found_in_trace >> exact_optimal`.
- **Status:** Wait until full-scale trace auditing measures post-decision score error (`estimated_score - true_score`) cleanly across multiple budgets (`B = 512, 2048, 8192`).

### Possibility D — Transformer Circuit / RASP-L / CoT C-RASP Mechanistic Account
- **Idea:** Map empirical cliffs onto fixed-depth/fixed-width transformer expressivity bounds (RASP-L, Zhou et al. 2024; C-RASP, Yang & Chiang 2024; CoT C-RASP, Jiang et al. 2025; Sanford et al. 2023 Match-3 width lower bound; Barrington 1989 / Merrill et al. 2024 `S_5` depth lower bound) and a multiplicative `breadth × depth` frontier.
- **Archived Draft Proofs:** Kept in `paper/APPENDIX_A.md` (removed from `paper_draft.html` until data justifies Level 4 theorizing).
- **Causal Test (On Hold):** Iso-parameter depth-vs-width comparison (`Minitron-4B-Depth-Base` 16L×4096d vs. `Width-Base` 32L×3072d; `Qwen3-4B` vs. `Qwen3-8B`).

### Possibility E — Connection to Erotetic Theory of Reasoning (ETR, Richardson et al., ICLR 2026)
- **Idea:** Multi-world / multi-input failures ("picking a candidate that scores huge on Input 1 while crashing on Input 2") may be a quantitative optimization analog of ETR focal-world collapse in deductive logic.
- **Status:** Only test/claim if we design an unbiased multi-input task without heavy-handed World 1 vs. World 2 planting.

### Possibility F — Thinking-Budget Cutoff Questions (Informed vs. Hard Cutoffs)
- **Idea:** Limiting LLMs to explicit thinking budgets forces them to prioritize rather than exhaustively simulate every candidate. Three clean Level 1–2 empirical questions to test once the redesigned Python task is finalized:
  1. **Informed vs. Uninformed Budget:** Under the exact same hard cutoff (e.g., 500 thinking tokens), does *telling the model its budget upfront* improve `percentile_rank` compared to silently cutting it off?
  2. **Graceful Degradation vs. Cliff:** As thinking budget shrinks (`4096 → 1024 → 256 → direct`), does `percentile_rank` degrade smoothly (good anytime prioritization) or collapse abruptly toward random (`0.50`)?
  3. **Budget Allocation Across `C(n, k)` vs. `eval_steps_per_input`:** At equal theoretical `C(n, k) × eval_steps_per_input` under a tight budget, do models lose more accuracy from larger candidate breadth or deeper per-candidate evaluation?

---

### Possibility G — Candidate Practical Implications for Users & Model Builders
*(Moved out of Section 5 of `paper_draft.html` until full-scale data validates each point.)*
- **For Model Users / Agent Builders:**
  1. Diagnose whether a task is failing from verification noise vs. greedy proposal fixation before deciding between longer CoT and deterministic tool offload.
  2. Test whether pairing tools with explicit call budgets or pruning instructions reduces naive tool brute-forcing on smaller models (note: not a blanket "never" rule—brute-force is fine whenever the search space is smaller than the tool budget).
- **For Model Builders (RLVR / Post-Training):**
  1. Train calibrated candidate pruning and non-greedy proposal diversity, not just longer CoT traces.
  2. Reward exact verification of promising candidates rather than noisy wide scans.
  3. Stratify training curricula by choice coupling (`greedy_gap` / `backtrack_count`) rather than surface problem size alone.

---

## Part 3 — Authoring & Style Guardrails
1. **Follow the Analysis Ladder:** Keep `paper_draft.html` strictly at Level 1–2 (data + empirical patterns) until scaled results support Level 3–4 claims.
2. **Never invent new jargon without checking first:** Always discuss proposed terms (like "CoT-RASP" or "Tool-Induced Cognitive Offloading") with Keenan before putting them into the paper.
3. **Prefer clear CS variable names over cryptic single-letter math symbols:** Use readable names like `num_candidates`, `loop_cycles`, `num_test_inputs`, `tokens_used`, `greedy_normalized_score`, and `optimal_found_in_trace` instead of bare `N_eff`, `B`, `c_worlds`, or `rho_greedy`.
