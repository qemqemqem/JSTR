# Paper Insights & Possibilities Notebook

*Working notebook organized along the **Analysis Ladder**:*
- **Level 1:** Surface-level observations (what does the data show?)
- **Level 2:** Patterns in the data *(current focus of `paper/paper_draft.html`)*
- **Level 3:** Patterns in the patterns *(parked below until scaled data confirms)*
- **Level 4:** Deeper mechanistic theorizing *(parked below — do NOT commit to in `paper_draft.html` yet)*

---

## Part 1 — Level 2 Patterns & Methodological Audit

### Clean v3 Binary `2^n` Full Study (`deepseek/deepseek-v4.1-flash`, `DeepInfra fp8`, 960 Evals, 0 Errors, \$5.77)
1. **Atomic Manual-Eval Cost Is Strictly Linear (`Block 1`, 80/80 = 100% exact):**
   - `s=1`: `259` median toks (`15.2` ops), `s=2`: `455` (`31.1` ops), `s=4`: `894` (`60.3` ops), `s=6`: `1,341` (`92.9` ops) → constant **`~14.6` tokens per executed AST op**.
2. **Search Effort Collapses Across Depth & Scales `~Linearly in n` (`Block 2`, 20-cell `2^7..2^14 × s=1..6`, 192/200 = 96.0% exact, 197/200 uncapped):**
   - `b_C = +0.041 [0.012, 0.070]` (**`2× C → 1.03×`**) vs. `b_ops = +0.963 [0.886, 1.036]` (**`2× ops → 1.95×`**), `R² = 0.819`, `p = 0.0002`, ratio `23.5×`.
   - Dividing cell median tokens by `tokens_per_manual_eval(s)` collapses `s ∈ {1, 2, 4, 6}` onto a single line growing linearly in `n`: **`~3.4 · n` equivalent manual evaluations** (`~19` at `n=7` → `~49` at `n=14` across a `128×` explosion in `2^n`!).
3. **The Mid-Price Tool Trap — U-Shaped Valley in Pure-Overhead Tool Verbosity (`Block 3`, `s=4, B=12,000`, `40` pairs × `4` arms, `DeepInfra fp8`):**
   - Measured API token cost per call: `terse ~103` → `medium ~450` → `verbose ~913`.
   - Sharp rational demand decay: mean calls drop **`72.4 → 12.8 → 1.9`**.
   - **U-shaped accuracy valley:** `No-Tool 30.0% (12/40)` · `Terse 27.5% (11/40)` · **`Medium 10.0% (4/40, −20.0 pp vs NT, McNemar p = 0.0386, Wilcoxon pct p = 0.0017)`** · `Verbose 22.5% (9/40, Wilcoxon pct p = 0.0274 vs Medium)`.
   - **Smoking gun:** On `Medium` and `Verbose`, whenever the model *actually invoked* the tool it scored **`0/33 (0.0%)` exact** (`0/24` on `Medium`, `0/9` on `Verbose`); every single win came from runs where it *declined* the tool (`4/16 = 25.0%` on `Medium`, `9/31 = 29.0%` on `Verbose` — matching `No-Tool`'s `30.0%`)!
4. **Methodological Discovery — Tool-Schema Chat Template Shift (`Block 3`, `s=2, B=8,000`, `80` pairs):**
   - Even on the identical `DeepInfra fp8` provider, passing `tools=[...]` shifts `deepseek-v4.1-flash` from telegraphic RLVR reasoning (`"We need solve..."`) to full-sentence agentic reasoning (`"Let me analyze..."`), lifting `s=2, B=8k` accuracy from `51.2% → 66.2%/67.5%/68.8%` (`p = 0.0094`) even when `73/80 (91%)` of `Verbose` runs made `0` tool calls! That makes our within-schema `terse → medium → verbose` comparison at `s=4` completely confound-free (and makes the `Medium` drop *below* `No-Tool` despite the template tailwind even more striking!).
5. **Explicit Feasibility Control (`Block 4`) & Unfiltered Binary Greedy (`Block 5`):**
   - At feasible `n=7 (2^7=128)`, `Terse Tool` hits `30/30 (100%)` vs `86.7%` No-Tool while still pruning `>90%` (`mean 12.1` calls, `α = 9.5%`).
   - On `80` unfiltered binary tasks (`n=10, s=2`), accuracy is `79/80 (98.8%)` (`100%/100%/98%` across `0/2/3+` overrides) with `0.0%` greedy error match.

### Clean v2 Full-Sweep Findings (2,047 Evals, 5 Open-Weights Models, `max_tokens = 65,536`, \$31.04)
1. **Pattern 1 — Evaluation Depth Dominates Search-Space Size Across Every Strong Reasoning Family (`Stage 1`, 15-cell grid, `143×` breadth × `6×` depth):**
   - Fitting $\log(\text{tokens}) = b_0 + b_C \log C(n, k) + b_{\text{ops}} \log(\text{mean\_executed\_ops})$ on uncapped completions gives high explanatory power (`R² = 0.685–0.789`) across all four strong models:
     - `qwen/qwen4-35b-a3b` (`n=111`, `87.0%` exact): `2× C → 1.06×` tokens vs. **`2× depth → 2.21×` tokens** (equiv. `~6,950×` search-space growth, `R² = 0.769`).
     - `deepseek/deepseek-v4.1-flash` (`n=104`, `90.2%` exact): `2× C → 1.11×` vs. **`2× depth → 1.78×`** (equiv. `~49×` search space, `R² = 0.789`).
     - `qwen/qwen3.8-flash` (`n=102`, `90.9%` exact): `2× C → 1.08×` vs. **`2× depth → 1.82×`** (equiv. `~183×` search space, `R² = 0.685`).
     - `openai/gpt-oss-120b (high)` (`n=116`, `77.2%` exact): `2× C → 0.98×` (flat!) vs. **`2× depth → 1.66×`** (`R² = 0.707`).
     - Weak control `openai/gpt-oss-20b (high)` (`n=102`, `25.6%` exact, `43.3%` cap rate): flat on both (`0.95×` vs. `1.10×`, `R² = 0.052`).
   - **Striking corner observation:** At `C = 8,008, steps = 1`, all four strong models combined solved **32/32 (100.0%)** tasks with `0%` token caps!
2. **Pattern 2 — Clean `No-Tool` Beats `Unlimited-Tool` on Standard Random Tasks (`Stage 2`, `N = 237` pairs, ZERO contrived traps!):**
   - **Pooled across all 4 strong models (`C ∈ {2,002, 8,008}`, `s = 2`, All Tasks, zero exclusions):** No-Tool **`80.6%` (`191/237`) > Unlimited-Tool `71.3%` (`169/237`)** (`−9.3 pp`, discordant `47 vs. 25`, exact McNemar **`p = 0.0128`**).
   - Every single model had `No-Tool >= Unlimited-Tool`, led by `qwen/qwen4-35b-a3b` (**`84.7% → 61.0%`**, `−23.7 pp`, `19 vs. 5`, **`p = 0.0066`**; at `C = 8,008`: **`89.7% → 55.2%`**, `11 vs. 1`, **`p = 0.0063`**).
3. **Pattern 3 — Sharp Capability Crossover on Trap 1 (`Natural Isolated Peak`, `Stage 3`, `N = 236` pairs) & Trap 2 Negative Control:**
   - On `qwen4-35b-a3b`, Unlimited-Tool still **harms** accuracy (**`81.7% → 61.7%`**, `−20.0 pp`, `17 vs. 5`, **`p = 0.0169`**; at `s = 2`: **`96.8% → 71.0%`**, `9 vs. 1`, `p = 0.0215`).
   - On `openai/gpt-oss-120b (high)`, Unlimited-Tool **rescues** accuracy (**`38.3% → 60.0%`**, `+21.7 pp`, `6 vs. 19`, **`p = 0.0146`**; at `s = 4`: **`16.7% → 43.3%`**, `2 vs. 10`, `p = 0.0386`).
   - `qwen3.8-flash` gains modestly (`71.4% → 76.8%`) while dramatically cutting 64k caps (`29 → 2`) and slashing median tokens (`65.5k → 24.1k`); `deepseek-v4.1-flash` drops slightly (`75.0% → 66.7%`).
   - **Negative Control (Trap 2 — Constructive Flat-Plateau Unlock, Stage 0.5 pilot, `N = 24` pairs/model):** All three tested strong models scored `92%–96%` in *both* No-Tool and Unlimited-Tool — flat `x = 1` returns give zero attractive local peak, so models just read the code statically.
4. **Trace-Level Decomposition of Unlimited-Tool Token Spend & Failure Modes (Stages 2 + 3 Combined):**
   - Why do models spend 20k–65k tokens with Unlimited-Tool while making only `0–21` calls (`α = 0.24%–1.86%`)? Verbatim trace inspection reveals three concrete mechanisms:
     1. **Turn-1 Tool Paralysis (Zero-Call Stalls):** `22/119 (18.5%)` of `qwen4` runs (`22/22` hitting 65,536!) and `29/121 (24.0%)` of `deepseek` runs (`25/29` capped) burn the entire 64k budget on Turn 1 without ever invoking `eval_candidate`—vs. only `1.8%` on `qwen3.8` and `5.0%` on `gpt-oss-120b`.
     2. **Redundant Mental Simulation Between Tool Calls:** Models spend 1k–2k tokens hand-tracing functions in English between oracle queries instead of delegating arithmetic to the tool.
     3. **Active-Tool Early Stopping (`calls ≥ 1`):** Even excluding zero-call stalls, `qwen4` (`n=97`) cuts median thinking tokens by 40% (`27.2k → 16.3k`) while still trailing No-Tool (`19 vs. 10` discordant), stopping on `99.6th–99.95th` percentile local peaks.
5. **Pattern 4 — Universal & Unfiltered Greedy-Heuristic Diagnostics (`Stage 4`, `N = 80`/model + `Stage 1`):**
   - All four strong models maintain **`85%–100%` exact accuracy** across `num_greedy_overrides ∈ {0, 1, 2, 3+}` with **`0.0%` exact sequential-greedy matches across all 73 combined Stage 1+4 errors** (`closer_to_greedy`: `6.5%` `gpt-oss-120b`, `17.6%` `deepseek`, `22.2%` `qwen4`, `28.6%` `qwen3.8`).
   - Weak `gpt-oss-20b (high)` scores `30%/40%/16%/25%` (`pct: 0.81 → 0.72 → 0.69 → 0.64`) and leans closer to greedy on **`38.5%` of its 161 Stage 1+4 errors** (`1.9%` exact greedy match).

### Clean v2 Stage 0 Calibration Findings (Standard `max_tokens = 65,536`, `512`-Tok Fallback, Model-Aware `reasoning` Config)
1. **Two Major Pilot Confounds Caught & Fixed (All Prior 20k Runs Archived & Excluded from v2 Paper):**
   - **Confound A — `20,000`-token ceiling caused artificial crashes & sign reversals:** On `(14, 5, s=4)` where `qwen4-35b-a3b` previously scored `8%` (`11/12` timed out at 20k), raising the ceiling to the standard `65,536` let `qwen4-35b-a3b` finish naturally in `33k–43k` tokens and solve `(14, 5, s=4)` to exact optimality! Similarly, on `deepseek-v4.1-flash`, our `512`-token forced-answer fallback recovered the exact optimum (`1.000`) when the model was still self-verifying at 65,536 tokens.
   - **Confound B — `gpt-oss-120b` "Effort Collapse" was an OpenRouter `reasoning` parameter artifact:** Passing `reasoning.max_tokens = 16000` (mutually exclusive with `effort` on OpenRouter) left `openai/gpt-oss-120b` in low/default effort (`90–971` tokens, 40% exact, giving up on `s=4`). Switching to `reasoning.effort = "high"` jumped `gpt-oss-120b` to **10k–22k tokens and 5/5 (100%) exact**—including solving the exact `q4_n8_k3_s4_0` task where it previously surrendered in 90 tokens! (`gpt-oss-20b` also jumped from `65–83` tokens to `4.1k–7.1k` tokens under `effort = "high"`.)
2. **Unit-Exact Elasticity Framing (For Stage 1 Clean v2 Regressions):**
   - Fit `tokens_used ∝ C(n, k)^{b_C} · mean_executed_ops^{b_ops}` with `< 2%` truncation.
   - Report in concrete units: token multiplier per `2×` increase in `eval_steps_per_input` ($2^{b_{\text{ops}}}$) vs. per `2×` increase in `C(n, k)` ($2^{b_C}$), plus equivalent search-space multiple $2^{b_{\text{ops}} / b_C}$ matching a `2×` depth increase.
3. **Clean Tool Comparison (`No-Tool` vs. `Unlimited-Tool`) + Two Tool Traps Ready:**
   - Standard random `No-Tool` vs. `Unlimited-Tool` at `65,536` removes both the 20k timer and the arbitrary 12-call cap.
   - **Trap 1 (Filtering — Natural Isolated Global Peak, `generate_isolated_peak`):** Uniform random grammar filtered for a strict 1-swap local peak in `>= 95th` percentile sharing `<= 1` function with `S*` (`0.56s/task`).
   - **Trap 2 (Constructive — Flat Plateau + Hidden State Unlock, `generate_flat_plateau_unlock`):** `96%–99.9%` flat `x = 1` plateau with one hidden `k`-function unlock chain, one smaller reachable decoy payoff, and one larger unreachable mirage payoff (`0.01s/task`).
4. **Universal Greedy-Choice Match Metrics Added to EVERY Evaluation:**
   - Every scored response now logs `matches_seq_greedy`, `matches_unary_greedy`, `overlap_with_opt`, `overlap_with_seq_greedy`, `closer_to_greedy_than_opt`, and `num_greedy_overrides`.
5. **Token-Budget Awareness Dropped from v2 Spend:**
   - Well-studied in 2025–2026 literature (*s1*, Muennighoff et al. 2025; *L1/LCPO*, Aggarwal & Welleck COLM 2025; *TALE*, Han et al. 2025). Cite briefly; focus v2 spend on our core questions.

### [ARCHIVED / CONFOUNDED PILOT — EXCLUDED FROM v2 PAPER] Earlier 20k-Ceiling Study (5,114 Evals, $14.61)
*(Kept strictly as historical lab notes explaining why we upgraded to `max_tokens = 65,536`, `effort="high"` for `gpt-oss`, `512`-tok fallback, and `No-Tool` vs. `Unlimited-Tool`.)*
1. **Universal `6.4×–8.5×` `b_ops / b_C` Ratio Across Strong Reasoning Families — and Negative `b_ops` (Effort Collapse) in Under-Thinking Models:**
   - Replicated across 3 distinct strong reasoning models (`qwen/qwen4-35b-a3b`: `b_ops = 0.901, b_C = 0.115 [7.9×]` over extended `steps ∈ {1,2,3,4,6}`, `R² = 0.672`; `deepseek/deepseek-v4.1-flash`: `0.854 vs 0.134 [6.4×]`, `R² = 0.652`; `qwen/qwen3.8-flash`: `0.538 vs 0.068 [7.9×]`, `R² = 0.503` while strictly honoring `reasoning_budget = 16,000`).
   - **Greedy-unfriendliness invariance (`qwen4` extended, `n = 172`):** Splitting at median `seq_greedy_pct = 0.80` gives `b_C = 0.122, b_ops = 0.906` (`7.4×`) on harder greedy-unfriendly tasks vs. `b_C = 0.108, b_ops = 0.893` (`8.2×`) on milder tasks.
   - **Effort Collapse (`openai/gpt-oss-120b` & `20b`):** Instead of scaling tokens up as functions deepen, `gpt-oss-120b` collapses from `799` median tokens at `steps = 1` to `117` median tokens at `steps = 4` (`b_ops = −0.883`, `95% CI [−1.135, −0.624]`), with verbatim traces reading `"Try brute mental? ... Hard. Guess high: f5 then f6 then f8."` `gpt-oss-20b` collapses even earlier (`856 → 138` tokens at `steps = 2`).
2. **High-Power (`N = 597` Fresh Pairs) Tool Sign-Reversal Paradox & Budget-Induced Call Aversion on `qwen/qwen4-35b-a3b`:**
   - **Sign Reversal between All Tasks vs. Both-Parsed Tasks:**
     - **All Tasks (`n = 597`):** `cap12` *raises* overall exact accuracy from `63.7% → 68.3%` (`p = 0.0474`; at `C = 2,002`, `n = 397`: `58.7% → 65.2%`, `p = 0.0255`) by cutting 20k-token timeouts from `163 → 47` (`131 → 34` at `C = 2,002`).
     - **Both-Parsed Tasks (`n = 409`, where both finished cleanly):** `cap12` causes a **highly statistically significant `−8.6 pp` drop** in exact optimality (**`88.8% → 80.2%`**, discordant **`62 vs 27`**, exact two-sided McNemar **`p = 0.00027`**; at `C = 2,002`, `n = 251`: **`88.8% → 78.1%`**, discordant **`40 vs 13`**, **`p = 0.00027`**).
   - **Smoking-Gun Mechanism — Budget-Induced Call Aversion (NOT Exhausting Calls):**
     - Across all `62` discordant `No-Tool WIN / cap12 LOSS` pairs, `cap12` stopped voluntarily at **median `3.0` calls** (`mean 3.45`, **`51/62` used `≤ 5` calls**, only **`1/62`** hit 12 calls, **`0/62`** queried the true optimum!), cut thinking tokens by 31% (`13,196 → 9,050`), and settled for a **`0.9980`** median-percentile local optimum.
     - Simply removing the stated 12-call cap (`unbounded`, `n = 299` pairs) raises mean calls to **`11.0`** — *still under 12!* — and **completely eliminates the Both-Parsed harm (`88.0% vs 87.0%`, `14 vs 12`, `p = 0.845`)**!
   - **Cap Disclosure × Exploration Instruction Test (`N = 150` paired `C = 2,002` tasks, 447 new evals, $2.19) — REFUTES mere prompt-wording artifact and CONFIRMS cognitive offloading:**
     - Crossing `(Stated 12 vs. Hidden 12)` × `(Normal vs. Explore)` cleanly tripled mean tool calls (`2.83 → 7.50 → 8.21 → 9.36`; median `3.0 → 12.0`), **yet ALL FOUR `cap = 12` conditions STILL lost significantly to No-Tool on finished runs**:
       - `Stated 12 + Normal`: `89.4% → 75.5%` (`17 vs 4`, `p = 0.0072`), med toks `9,794`
       - `Hidden 12 + Normal`: `89.0% → 79.1%` (`12 vs 3`, `p = 0.0352`), med toks `9,775`
       - `Stated 12 + Explore`: `87.4% → 75.8%` (`16 vs 5`, `p = 0.0266`), med toks `10,312`
       - `Hidden 12 + Explore`: `89.1% → 77.2%` (`13 vs 2`, `p = 0.0074`), med toks `9,319`
     - **Why:** Tool access itself shifts ~3,000 tokens out of static white-box code analysis (`12,933 → ~9,300–10,300` tokens) into interactive probing; once that shift happens, 12 black-box queries are not enough to recover global optimality in `C = 2,002`. Removing the hard 12-call ceiling (`Unlimited`, `57/149` using `≥ 12` calls, `12,131` med tokens) directly beats `Hidden 12 + Normal` (`20 vs 8`, `p = 0.0357`) and closes the gap vs. No-Tool (`87.5% vs 84.1%`, `p = 0.581`).
   - **Model-Dependent Tool Regimes (5-Model Replication, `N = 36` shared pairs):**
     - `qwen/qwen3.8-flash`: clean monotonic gain (`83.3% → 91.7% cap12 → 97.2% unbounded`, `0` timeouts, halving median tokens `16,280 → 9,333`).
     - `openai/gpt-oss-120b`: flat low exact (`19% → 22% / 17%`), massive `percentile_rank` boost (`0.800 → 0.945 cap12`, Wilcoxon `p = 0.00042`; `→ 0.978 unbounded`, `p = 0.00016`).
     - `deepseek/deepseek-v4.1-flash`: tied at `94%–100%` exact on Both-Parsed (`0 vs 0`), but tool overhead increased 20k timeouts (`10 → 15` unparsed).
3. **Budget Awareness Separates Models Sharply (5-Model Silent vs. Informed Curves):**
   - `qwen/qwen3.8-flash` actively honors stated budgets (`self_finished = 64%/72%/75%/42%` at `T = 500/1k/2k/4k`) and beats silent prefix truncation at every `T`, nearly doubling exact accuracy at `T = 4,000` (`47%` informed vs. `25%` silent).
   - `qwen/qwen4-35b-a3b` and `deepseek/deepseek-v4.1-flash` climb smoothly under silent truncation (`0% → 75%` exact, `0.61–0.65 → 0.97–0.99` pct by `T = 8,000`) but rarely self-finish (`0%–14%` at `T ≤ 4,000`).
4. **Appendix A Greedy Diagnostic Separates Weak vs. Strong Models (`N = 40` Unfiltered):**
   - Strong models (`qwen4`, `qwen3.8`, `deepseek-v4.1`) stay flat at `73%–100%` across `0..3+` greedy overrides.
   - Weak `openai/gpt-oss-20b` is the only model declining monotonically (`27% → 11% → 13% → 0%` exact; `0.76 → 0.60` pct).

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
4. **Name crossed comparisons explicitly (`Factor A × Factor B`), never generic `"2×2"`:** Always spell out what is actually being crossed (e.g., `Cap Disclosure × Exploration Instruction`), especially when the chart is a bar chart rather than a quadrant plot.
