# JSTR Project State Report

**Last updated:** December 16, 2026  
**Repository:** `https://github.com/qemqemqem/JSTR` (branch `main`)  
**Primary Author:** Andrew Keenan Richardson  
**Cumulative Experimental Spend:** `$79.53` across `13,288` archived evaluations (`15` run directories under `results/`, gitignored; draft-2 follow-ups `$16.15`)  
**Remaining OpenRouter Credit Balance:** `~$76` (after `$100` top-up on Dec 16, 2026, and the `$16.15` draft-2 follow-ups)

---

## 0. Draft 2 Update (2026-12-16, PR #34): read this first

Draft 1 is frozen under `paper/drafts/draft1` (tag `draft-1`). Draft 2 (`paper/content.yaml`) adds a Related Work section, pre-registered follow-ups and cross-model checks. The plan is in `paper/PREREG_v3_followups.md` (tag `prereg-v3-followups-2026-12-16`, plus Amendment 1). Results are in `results/v3_followups/` (gitignored). The summary is in `paper/data/v3_followups_summary.json`, produced by `python3 -m jstr.analysis.v3_followups`; figures come from `python3 -m jstr.analysis.v3_followups_figures`. A hostile audit recomputed every number from the raw JSONL, and all of them matched. Its framing fixes have been applied.

**Draft-1 claims that are superseded** (Section 1 below still states them as they were):
- **"U-shaped Mid-Price Tool Trap"** is superseded. In the pre-registered replication (120 instances × 9 arms + 1 amendment arm, n = 12, s = 4, B = 12k), H1 was confirmed: no tool 44.2% → 28.3% at 360 charged tokens per call (McNemar p = 0.005). H2 was not: 1,000 vs 360 gave 35.0% vs 28.3%, p = 0.26. So the curve is not called U-shaped. The paper describes it as a dip deepest at 180–360 tokens per call. Accuracy at 1,000 per call equals the dummy tool's (35% vs 36%).
- The controls cannot yet separate price from tool presence, or displaced thinking from distraction:
  - Dummy tool vs no tool: 36% vs 44%, Holm p = 0.43.
  - Uncharged-filler arm: 39%, with a paired CI from −16 to +6 points.
  - The only clean price-alone contrast (same tool prompt) is terse vs 360: 41% vs 28%, exploratory p = 0.03.
  - Draft 1's s = 2 slice went the other way: tools raised accuracy from 51% to 66–69%.
- **"~224 tokens per statement per function"** is superseded. 224 is per unit of s for a subset of about 5 functions. Per executed function-statement the cost is 48.7 tokens, which defines the *read-through* unit: tokens / (n × s × 48.7). The new term needs Andrew's sign-off.
- **Tool prices of "103 / 450 / 913 tokens per call"** are superseded. Those were API prompt growth. The budget actually charged 3 / 362 / 986.
- **"Jointness adds nothing beyond code length"** (from the 2026-12-16 review) is reversed. The pooled fit was confounded across s, because the share of variance beyond pairwise rises with s (r = 0.69). Within an (n, s) cell the coefficient is 0.72 [0.32, 1.10], about 9% more tokens per within-cell SD (12 points). This result is exploratory.
- **"Search costs a flat 11–22 read-throughs"** is superseded. Read-throughs rise with n even inside the grid (slope 0.28 in log n, CI 0.06–0.48). At s = 1 they roughly double from n = 7 (11) to n = 20–24 (about 21).

**New results:**
- **Large n, pre-registered.** 65 new instances: n = 16, 20, 24 at s = 1 and n = 16, 18 at s = 2.
  - All 65 were solved and none hit the ceiling.
  - The power law beats the exponential on out-of-sample MSE in log tokens, 0.117 vs 0.150; code length alone scores 0.226.
  - The win is **not decisive**. The exponential is closer in 3 of 5 cells, and it wins without n = 24 (0.115 vs 0.130). The bootstrap MSE gap has a CI of −0.017 to 0.083.
  - At s = 1 the local exponent is 1.45 over n = 7–14 and 1.19 over n = 16–24.
  - Median tokens at s = 1 rose 6.3× from 2^7 to 2^24.
- **Interaction spectrum.** Exact Walsh–Hadamard shares from all 2^n scores, for 385 instances. On the 200 grid instances the median additive R² is 0.35, and 33% of the variance lies beyond pairwise.
- **Cross-model, exploratory (Appendix B).** Same 100 grid instances per model:

  | Model | Slope vs lines of code | Elasticity in 2^n | Optimal | Hit ceiling | Median read-throughs |
  |---|---:|---:|---:|---:|---:|
  | deepseek-v4.1-flash | 1.04 | 0.19 | 95 | 1 | 13.4 |
  | qwen3.8-flash | 1.09 | 0.17 | 92 | 10 | 13.1 |
  | qwen4-35b-a3b | 1.55 | 0.22 | 74 | 22 | 16.4 |
  | gpt-oss-120b (high) | 0.73 | 0.07 | 64 | 3 | 4.6 |

  Tool-price slices: 60 instances × 4 arms, with budget and prices scaled per the pre-registration (Appendix B, Table B2). **The mid-price drop did not recur**:
  - DeepSeek on the same 60 instances: 26 → 17 of 60 (p = 0.06).
  - qwen4: 11 → 13 at the mid price (p = 0.82); 11 → 5 at the high price (p = 0.15).
  - qwen3.8: 14 → 24 (p = 0.052, paired CI +2 to +32 points). This is mostly a parse artifact: 12 vs 3 runs gave no answer. On the 45 pairs where both runs answered, it is 6 vs 11 discordant (p = 0.33).
  - gpt-oss: uninformative. 31–46 of 60 runs per arm returned an empty forced answer, 159 of 161 after using all 512 tokens. The runner sends `reasoning: {enabled: false}`, but on an HTTP 400 it silently retries without the field (`jstr/runner/openrouter.py`), so the records can't say whether the model ignored the request or the request was dropped.
  - **Protocol B's forced-answer turn is not comparable across models.** Fix it before any further cross-model tool work, e.g. allow reasoning plus a larger forced budget, log the forced turn's reasoning and retry status, or use a lenient answer parser.
  - **Caveat on matched budgets:** the per-model budget scaling uses fits that leave capped runs out. qwen4's budget is therefore probably tighter than matched (fit 42.5k vs an observed cell median of 47.6k at n = 12, s = 4).
- **Follow-up spend:** see LOG.md.

**Recommended next experiment:** manipulate jointness at fixed code length. A generator would plant interactions of a chosen order at fixed n and s, then sweep the share of variance beyond pairwise and look for a threshold, as in (2+p)-SAT. Two cheap checks would come with it: a refit on rank-transformed scores, and solver-side hardness measures.

---

## 1. Executive Summary

The **Joint Selection Theory of Reasoning (JSTR)** project studies how reasoning large language models (LLMs) allocate test-time compute when solving NP-hard combinatorial subset-selection problems—where a model must jointly choose a subset of interacting components to maximize a deterministic score—and when giving those models an exact evaluation tool helps versus hurts.

After two earlier prototype phases (legacy multi-domain benchmarks and a fixed-cardinality `C(n, k)` Python suite), the project is now centered on a clean **v3 Full Binary `2^n` Python Subset-Selection Benchmark**: given `n` deterministic, procedurally generated Python functions `f1, ..., fn` that sequentially transform an integer `x` and a shared `state` dictionary, choose *any* subset `S ⊆ {f1, ..., fn}` (`2^n` configurations) maximizing `score(S) = x - len(S)`.

### Headline Verified Findings (Active v3 Binary `2^n` Study)
*Primary dataset: `deepseek/deepseek-v4.1-flash` pinned `960/960` to `DeepInfra fp8` (`0` errors, `$5.77`, saved under `results/v3_binary_v41_flash/`).*

1. **Function depth dominates search-space size by `5.4×` (polynomial scaling on an exponential problem):** Across a 20-cell unconstrained grid (`2^7 = 128` to `2^14 = 16,384` subsets × `steps_per_func` `s ∈ {1, 2, 4, 6}`), the model found the unique global optimum on **`192/200` (`96.0%`)** of problems (`197/200` finishing below the `65,536`-token ceiling). Regressing log thinking tokens on the two orthogonal manipulated knobs (`n = 197`, `R² = 0.794`, `p = 0.0002`):
   - Doubling per-function statement depth (`s`) multiplies thinking tokens by **`1.97×`** (`b_s = +0.977`, 95% CI `[+0.896, +1.057]`).
   - Doubling the binary search space (`2^n`) multiplies thinking tokens by only **`1.13×`** (`b_C = +0.181`, 95% CI `[+0.153, +0.210]`).
   - Equivalently, thinking tokens grow polynomially in `n` rather than exponentially in `2^n`: **`tokens ∝ n^1.28 · s^0.98`** (`R² = 0.797`).
2. **Up to `151×` faster than random-order search (`~3.4n` equivalent manual evaluations):** In an isolated single-subset evaluation calibration (Block 1, no search, no tools), the model computed the true score on **`80/80` (`100%`)** of trials at a strictly linear **`~224` tokens per statement per function** (`259`, `455`, `894`, `1,341` median tokens for `s = 1, 2, 4, 6`). Dividing full-search tokens by single-evaluation cost collapses all four depths onto `~3.4n` equivalent manual evaluations (`19.4` at `n = 7` up to `46.8` at `n = 14`), corresponding to a **`151×`** speedup over random-order search at `2^14 = 16,384` subsets. Verbatim traces show white-box static code analysis (dead-branch and invariant elimination).
3. **Budgeted pure-overhead tool verbosity produces a U-shaped "Mid-Price Tool Trap":** Under an explicit shared token budget (`n = 12`, `2^12 = 4,096`, `s = 4`, `B = 12,000` tokens, `40` paired tasks × `4` arms), varying only pure-junk tool output length (`~103` vs. `~450` vs. `~913` measured tokens/call) drove sharp rational demand decay (`72.4 → 12.8 → 1.9` mean calls) and a U-shaped accuracy curve:
   - `No-Tool`: **`30.0%` (`12/40`)**
   - `Terse (~103 tok/call)`: **`27.5%` (`11/40`)**
   - **`Medium (~450 tok/call)`:** **`10.0%` (`4/40`)** — `−20.0 pp` vs. `No-Tool` (McNemar `p = 0.0386`, Wilcoxon percentile `p = 0.0017`)
   - `Verbose (~913 tok/call)`: rebounds to **`22.5%` (`9/40`)** (Wilcoxon percentile `p = 0.0274` vs. `Medium`)
   - **Key decomposition:** Across `Medium` and `Verbose`, whenever the model *actually invoked* the tool it found the optimal subset **`0/33` (`0.0%`)** of the time (`0/24` on `Medium`, `0/9` on `Verbose`); every single win occurred on runs where the model *declined* the tool (`4/16 = 25.0%` on `Medium`, `9/31 = 29.0%` on `Verbose`, matching `No-Tool`'s `30.0%`).
4. **Capable reasoning models are not relying on a sequential-greedy heuristic:** Across `80` unfiltered binary instances (Block 5, `n = 10, s = 2`), `deepseek-v4.1-flash` found the unique optimum on **`79/80` (`98.8%`)** regardless of how many greedy overrides were required (`100% / 100% / 98.0%` for `0 / 2 / 3+` overrides), with **`0.0%`** greedy error matches. This replicates across all four capable models in our `2,047`-evaluation `C(n, k)` cross-model dataset (`0.0%` greedy error matches across `73` combined errors; weak `gpt-oss-20b` is the sole model leaning toward greedy on `38.5%` of its errors).

### Current Manuscript & Repo Status
- **Paper workflow:** Approval-gated YAML pipeline (`paperkit/`, `paper/content.yaml`, `paper/outline.yaml`, `paper/PROSE_STATUS.md`). All `51` pieces (metadata, headers, prose, equations, tables, captions) are currently `approved: false` (rendered in red with no `"UNAPPROVED"` label) awaiting Andrew's piece-by-piece review.
- **Editorial state:** Recently edited for a **NeurIPS / ICML reviewer audience** (PR #32): Figures 1–3 redesigned (`n = 6` ON/OFF toggle schematic + clean orthogonal `steps_per_func` axes), Section 3 ceiling comparison clarified, API billing and provider details moved to Appendix D, and cross-model `C(n, k)` comparisons placed in Appendix B.

---

## 2. Project Evolution & Pivot History

The project went through four clear phases. Every historical run is logged in `LOG.md` and preserved in lossless JSONL under `results/` (gitignored).

| Phase | Dates | Task Formulation | Evals | Spend | Why We Moved On / Current Role |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Phase 0** | 2024 & Dec 9, 2026 | Legacy Dinner Party + Set; 4-organism prototype (`Match-k`, `S_5`, Zebra, planted `TransformPortfolio`) | 1,958 | \$3.29 | Planted synergy templates (`prime`/`catalyst`/`hazard`) felt contrived; 4 domains diluted focus and per-cell statistical power. Archived. |
| **Phase 1** | Dec 10–11, 2026 | Random AST Python `C(n, k)` + `state` dict (`max_tokens = 20,000`, `cap12` vs. unbounded) | 5,388 | \$16.90 | **Retired from paper** after audit caught two confounds: (1) `20k` ceiling caused 33%–92% empty-reply timeouts creating a sign reversal; (2) `reasoning.max_tokens` silently left `gpt-oss-120b` in low effort. |
| **Phase 2 (v2)** | Dec 15–16, 2026 | Clean `C(n, k)` up to `8,008` (`max_tokens = 65,536`, `effort="high"`, `512`-tok fallback, `No-Tool` vs. `Unlimited-Tool`, Trap 1 & 2, 5 models) | 2,445 | \$35.96 | **Complete 5-model cross-family reference (`2,047` main evals, `$31.04`).** Retained as **Appendix B** in the paper. Superseded as main benchmark by cleaner binary `2^n`. |
| **Phase 3 (v3)** | Dec 16, 2026 | **Full Binary `2^n` Python Subset Selection** (`score = x - len(S)`), Protocol A & explicit-budget Protocol B, pure-overhead tool verbosity, `DeepInfra fp8` pinning | 1,052 | \$7.23 | **Active primary benchmark & main paper.** (`46` `v4-pro` check + `46` `v4.1-flash` check + `960` full `v4.1-flash` study.) |
| **Total** | | **14 archived run directories** | **10,843** | **\$63.38** | All raw JSONL traces preserved locally |

### Why We Pivoted to Full Binary `2^n` (Phase 3)
1. **Unambiguously NP-hard & cleaner parameterization:** Choosing any subset `S ⊆ {f1, ..., fn}` eliminates the arbitrary cardinality parameter `k` in `C(n, k)`, leaving just two clean orthogonal knobs: search-space size `2^n` and per-function statement depth `steps_per_func` (`s`).
2. **Symmetric, explicit-budget tool evaluation:** Earlier `C(n, k)` Unlimited-Tool runs suffered from `18.5%–24.0%` Turn-1 zero-call stalls. In v3 Protocol B, both No-Tool and Tool prompts show a matched neutral example subset `S_ex` (a worked trace vs. an example tool call), state the exact token budget `B` and `2^n > M` impossibility math upfront, charge tool outputs against the shared budget `B`, and guarantee a `512`-token forced-answer turn when `B` is exhausted.
3. **Direct single-evaluation ruler:** Block 1 directly measures how many tokens the model spends evaluating *one* subset manually, putting search compute (`tokens_used`) and tool cost (`tokens_per_tool_call`) in the exact same token currency.

---

## 3. Benchmark & Protocol Specification (v3 Binary `2^n`)

Implemented in `jstr/tasks/python_binary.py` and verified by `tests/test_python_binary.py`.

### 3.1 Objective & Core Equations
Each instance defines `n` deterministic Python functions `f1, ..., fn` operating on integer `x` (initialized to `1`) and a dictionary `state` (numeric keys `'a'`, `'b'` initialized to `1`; boolean keys `'p'`, `'q'`, `'r'` initialized to `False`—including only keys actually referenced by `f1..fn`). Functions in a chosen subset `S ⊆ {f1, ..., fn}` execute once in ascending index order:

```python
def evaluate(S):
    x = 1
    state = {"a": 1, "b": 1, "p": False, "q": False, "r": False}  # only referenced keys
    for fn in sorted(S):
        x, state = fn(x, state)
    return x - len(S)
```

The unit inclusion cost (`- len(S)`) cleanly eliminates free no-op ties so irrelevant functions cannot pad a subset without penalty. Every instance is solved to exact global optimality over all `2^n` subsets via an `O(2^n)` prefix-DFS exact solver.

**Compute-accounting baselines (Section 1 of the paper):**
- `expected_tokens_no_tool = alpha * 2^n * tokens_per_manual_eval(s)`
- `expected_tokens_with_tool = alpha * 2^n * tokens_per_tool_call + planning_tokens`

where `alpha ∈ (0, 1]` is the effective fraction of the `2^n` search space evaluated.

### 3.2 Procedural Random AST Generator & Minimal Filters
- **Uniform random AST grammar:** Each function body contains `steps_per_func` (`s ∈ {1, 2, 4, 6}`) top-level statements drawn uniformly from guarded `if` blocks, balanced `if/else` blocks (conditions on `x`, `state['a']`/`'b'`, modulo checks, boolean flags, and compound `and`/`or` expressions), arithmetic updates (`+`, `-`, bounded `*`), and state mutations.
- **Static hygiene rules:** Reject dead/redundant overwrites and adjacent inverse add/sub cancellations so every statement contributes meaningfully.
- **Four minimal acceptance filters (active on Blocks 1–4; bypassed on Block 5 unfiltered greedy diagnostic):**
  1. **Unique interior optimum:** One unique maximum-scoring subset `S*` with `2 <= |S*| <= n - 1`.
  2. **Non-greedy:** Sequential-greedy percentile `<= 0.90` (so greedy heuristics cannot solve the instance).
  3. **No dominant monopoly function:** No single function appears in 100% of top-10% subsets (prevents silent collapse from `2^n` to `2^(n-1)`).
  4. **Non-flat score spread:** Score span `>= 10` (prevents degenerate flat landscapes).
- **Neutral example subset `S_ex`:** Selected near the 50th percentile of all `2^n` subsets (never in the top 10% or equal to `S*`) to illustrate formatting without leaking the solution.

### 3.3 Two Evaluation Protocols
- **Protocol A (Unconstrained Scaling + Single-Evaluation Calibration):**
  - `max_tokens = 65,536`, no tools, no artificial budget warning.
  - **Block 1 (`python_binary_eval`):** Give a single fixed subset `S` and ask for `evaluate(S)` directly (measures `tokens_per_manual_eval(s)` with zero search).
  - **Block 2 (`python_binary`):** Full 20-cell grid crossing `n ∈ {7, 8, 10, 12, 14}` (`2^7 = 128` to `2^14 = 16,384`) × `s ∈ {1, 2, 4, 6}` (`10` instances/cell = `200` problems).
- **Protocol B (Explicit-Budget Tool Economics):**
  - Shared cumulative episode budget `B` (`total_token_budget`) counted across model thinking tokens, tool-call arguments, **and** tool-response tokens. When `B` is exhausted, the runner triggers a single `512`-token forced-answer turn with reasoning disabled.
  - Prompts include a matched example (`S_ex` worked trace for No-Tool vs. `S_ex` example tool call for Tool arms), state `B` and the exact implied call capacity `M`, and explicitly note whether `2^n > M` (infeasible to exhaust) or `2^n <= M` (feasible).
  - **Pure-overhead tool verbosity manipulation (`tool_verbosity`):**
    - `terse`: `{"score": 42}` (`~3` est. response tokens; `~103` measured API prompt delta/call including call wrapper & thinking history).
    - `medium`: `{"score": 42, "log": "..."}` with 6 repetitions of zero-information boilerplate (`~363` est. response tokens; `~450` measured API tokens/call).
    - `verbose`: same JSON with 18 repetitions of zero-information boilerplate (`~986` est. response tokens; `~913`–`1,360` measured API tokens/call).

### 3.4 Standardized Metrics (Zero Jargon)
- **Optimal-subset accuracy:** Fraction of instances where the submitted subset equals the unique global optimum `S*`.
- **Percentile rank:** Fraction of all `2^n` subsets scored at or below the submitted subset (`1.000` = unique optimum; `0.500` = random guess).
- **Thinking / completion tokens** vs. **tool-output tokens** vs. **episode tokens** (`thinking + tool-output`).
- **Equivalent manual evaluations:** `median_search_tokens(n, s) / tokens_per_manual_eval(s)`.
- **Random-order search speedup:** Expected evaluations needed by random-order search to reach rank `r`, `(2^n + 1) / (r + 1)`, divided by `equivalent_manual_evaluations`.
- **Universal greedy diagnostics (logged on every evaluation):** `num_greedy_overrides`, `matches_seq_greedy`, `overlap_with_opt`, `overlap_with_seq_greedy`, and `closer_to_greedy_than_opt`.

---

## 4. Complete Verified Empirical Results

### 4.1 Primary Study: v3 Binary `2^n` on `deepseek/deepseek-v4.1-flash`
*Source: `results/v3_binary_v41_flash/v3_analysis_summary.json` (`960/960` pinned to `DeepInfra fp8`, `0` errors, `$5.77`).*

#### Block 1 — Single-Subset Manual Evaluation (`N = 80`, No Search, No Tools)

| `steps_per_func` (`s`) | Trials | Correct Score | Median Tokens | IQR | Mean Tokens | Tokens / (`s` × func) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 20 | `100% (20/20)` | `259` | `187–283` | `247` | `~259` |
| `2` | 20 | `100% (20/20)` | `455` | `366–550` | `493` | `~228` |
| `4` | 20 | `100% (20/20)` | `894` | `727–1,106` | `919` | `~223` |
| `6` | 20 | `100% (20/20)` | `1,341` | `1,019–1,793` | `1,462` | `~224` |

*(Across `n = 8` vs. `n = 12`, median single-eval tokens scale cleanly with subset size and depth: `204 → 284` at `s = 1`, `365 → 567` at `s = 2`, `708 → 1,109` at `s = 4`, `983 → 1,813` at `s = 6`.)*

#### Block 2 — 20-Cell Unconstrained Grid (`N = 200`, `192/200 = 96.0%` Optimal, `197/200` Uncapped)

**Orthogonal power-law regression** (`log(tokens) = b_0 + b_C log(2^n) + b_s log(s)`, `n = 197` uncapped, `R² = 0.794`, bootstrap `p = 0.0002`):
- **Function depth (`s`):** `b_s = +0.977` (`95% CI [+0.896, +1.057]`) → **`1.97×`** tokens per `2×` depth.
- **Search space (`2^n`):** `b_C = +0.181` (`95% CI [+0.153, +0.210]`) → **`1.13×`** tokens per `2×` search space (`5.4×` steeper for depth).
- **Polynomial fit in `n` and `s`:** `tokens ∝ n^1.28 · s^0.98` (`R² = 0.797`).

| `n` (`2^n`) | `s = 1` Med Toks (Opt) | `s = 2` Med Toks (Opt) | `s = 4` Med Toks (Opt) | `s = 6` Med Toks (Opt) | Mean Equiv. Manual Evals | Brute-Force Toks vs. 64k Ceiling | Random-Search Speedup |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| `7` (`128`) | `3,822` (`100%`) | `8,391` (`100%`) | `18,563` (`90%`) | `29,280` (`100%`) | `19.0` | `33k–172k` (`s=1,2` fit!) | `3.3×` |
| `8` (`256`) | `5,196` (`100%`) | `12,037` (`100%`) | `26,250` (`100%`) | `31,420` (`100%`) | `24.8` | `66k–343k` (`1×–5×`) | `5.2×` |
| `10` (`1,024`) | `6,065` (`100%`) | `19,562` (`90%`) | `31,291` (`100%`) | `39,150` (`90%`) | `32.7` | `265k–1.37M` (`4×–21×`) | `17×` |
| `12` (`4,096`) | `10,311` (`100%`) | `23,927` (`100%`) | `36,985` (`100%`) | `54,075` (`90%`, 20% cap) | `43.5` | `1.06M–5.49M` (`16×–84×`) | `49×` |
| `14` (`16,384`) | `11,450` (`100%`) | `29,849` (`100%`) | `38,261` (`90%`) | `56,552` (`70%`, 10% cap) | `48.7` | `4.24M–22.0M` (`65×–335×`) | **`151×`** |

- Across the `8` errors out of `200` instances, `0/8` (`0.0%`) matched the sequential-greedy subset (`1/8` was closer to greedy than to `S*`).
- Verbatim trace audit (`b2_n14_s1_1`) confirms **white-box static analysis**: the model proves `p` is never set `True`, collapses `f3` and `f5` to constants, proves `a` stays odd across all subsets, and decomposes the problem before checking only a handful of candidate configurations.

#### Block 3 — Protocol B Budgeted Tool-Verbosity Study (`n = 12, 2^12 = 4,096`, `N = 480`)

**Deep evaluation (`s = 4`, `B = 12,000` tokens, `40` paired tasks × `4` arms) — The U-Shaped Mid-Price Tool Trap:**

| Arm | Measured API Tok / Call | Optimal-Subset Acc | Mean Pct Rank | Mean Calls (Med) | Active Runs (`calls ≥ 1`) | Active-Run Optimal Acc | Declined-Tool (`calls = 0`) Optimal Acc | Med Think / Tool-Out Toks | Paired vs. `No-Tool` (McNemar / Wilcoxon pct) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `No-Tool` | — | **`30.0%` (`12/40`)** | `0.974` | `0.0 (0)` | `0/40` | — | `30.0% (12/40)` | `12.0k / 0.0k` | baseline |
| `Terse` | `~103` | `27.5%` (`11/40`) | `0.950` | `72.4 (65)` | `38/40` | `26.3% (10/38)` | `50.0% (1/2)` | `11.8k / 0.2k` | `p = 1.000` / `p = 0.116` |
| **`Medium`** | **`~450`** | **`10.0%` (`4/40`)** | `0.962` | `12.8 (13)` | `24/40` | **`0.0% (0/24)`** | `25.0% (4/16)` | `7.4k / 4.6k` *(active: `5.1k / 7.7k`)* | **`p = 0.0386`** / **`p = 0.0017`** |
| `Verbose` | `~913` | `22.5%` (`9/40`) | `0.974` | `1.9 (0)` | `9/40` | **`0.0% (0/9)`** | `29.0% (9/31)` | `12.0k / 0.0k` *(mean `10.6k / 1.9k`)* | `p = 0.549` / `p = 0.137` (`Verbose > Medium`: Wilcoxon **`p = 0.0274`**) |

**Shallow evaluation (`s = 2`, `B = 8,000` tokens, `80` paired tasks × `4` arms) — Tool-Schema Chat-Template Shift:**

| Arm | Optimal-Subset Acc | Mean Pct Rank | Mean Calls | Zero-Call Rate | Paired vs. `No-Tool` (McNemar / Wilcoxon pct) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `No-Tool` | `51.2%` (`41/80`) | `0.943` | `0.00` | `100% (80/80)` | baseline |
| `Terse` | `66.2%` (`53/80`) | `0.988` | `6.71` | `67.5% (54/80)` | `p = 0.0652` / `p = 0.0029` |
| `Medium` | `67.5%` (`54/80`) | `0.981` | `0.71` | `91.2% (73/80)` | `p = 0.0410` / `p = 0.0128` |
| `Verbose` | `68.8%` (`55/80`) | `0.994` | `0.31` | `91.2% (73/80)` | **`p = 0.0094`** / **`p = 0.0003`** |

- **Why `Verbose` beat `No-Tool` while making zero calls on `91.2%` of tasks:** Even on the identical `DeepInfra fp8` endpoint, passing `tools=[...]` triggers DeepSeek's agentic chat template (structured full-sentence reasoning `"Let me analyze..."`) instead of its no-tool telegraphic RLVR style (`"We need solve..."`). That makes within-schema comparisons (`terse` vs. `medium` vs. `verbose`) cleanly confound-free—and makes `Medium`'s `−20 pp` drop *below* `No-Tool` at `s = 4` (overcoming the template tailwind!) even stronger.

#### Block 4 — Explicit Feasibility Control (`s = 2`, `B = 8,000`, `30` pairs each)
- **Feasible (`n = 7`, `2^7 = 128`):** `Terse Tool` reached **`30/30` (`100.0%`)** vs. `No-Tool` **`26/30` (`86.7%`)** (`p = 0.125` McNemar, `p = 0.066` Wilcoxon), while still pruning `>90%` of the space (mean `12.1` calls, `alpha = 9.5%`).
- **Infeasible (`n = 12`, `2^12 = 4,096`):** `Terse Tool` **`15/30` (`50.0%`)** vs. `No-Tool` **`14/30` (`46.7%`)** (`p = 1.000` McNemar, `p = 0.024` Wilcoxon pct), with active-call runs (`5/13 = 38.5%`) trailing zero-call runs (`10/17 = 58.8%`).

#### Block 5 — Unfiltered Binary Greedy-Heuristic Diagnostic (`n = 10, s = 2`, `N = 80`)
- `0` greedy overrides (`n = 17`): **`100.0%`** optimal (`1.000` pct)
- `2` greedy overrides (`n = 12`): **`100.0%`** optimal (`1.000` pct)
- `3+` greedy overrides (`n = 51`): **`98.0%` (`50/51`)** optimal (`0.99998` pct)
- Single error (`1/80`): `0.0%` greedy match, `0.0%` closer to greedy than to `S*`.

---

### 4.2 Initial `deepseek/deepseek-v4-pro` Binary `2^n` Sanity Check
*Source: `results/v3_binary_check/` (`46` evals, `$1.24`).*
- **Block 1 (`16` evals):** `16/16` (`100%`) exact score; `690` (`s=1`) → `1,555` (`s=4`) median tokens (`~2.1×` more verbose per evaluation than `v4.1-flash`).
- **Block 2 (`12` evals, `2^8..2^14 × s=1..4`):** Replicated the depth-dominates-breadth pattern (`b_C = −0.012` vs. `b_ops = +0.828`), but `7/12` runs hit either the `65,536` token ceiling or a `13,000`-token endpoint cap on deep cells—showing `v4-pro` needs either lower `s` / higher ceiling or careful provider pinning before a full sweep.
- **Block 3 (`18` evals, `B = 8,000`):** Directional preview: `Terse 50% > No-Tool 33% > Verbose 17%`.

---

### 4.3 Cross-Model Fixed-Cardinality `C(n, k)` Reference (`v2_64k`, Appendix B)
*Source: `results/v2_64k/v2_analysis_summary.json` (`2,047` evals across 5 models, `max_tokens = 65,536`, `effort="high"` for `gpt-oss`, `$31.04`).*

#### Stage 1 — 15-Cell Unconstrained Grid (`C(n, k) ∈ {56, 210, 2,002, 8,008}`, `s ∈ {1, 2, 4, 6}`)

| Model | Uncapped `n` | Overall Optimal Acc | Cap Rate | `2× C(n, k)` Token Mult (`b_C`) | `2× Executed Ops` Token Mult (`b_ops`) | `R²` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen/qwen4-35b-a3b` | `111` | `87.0%` | `9.8%` | `1.06×` (`+0.090`) | **`2.21×`** (`+1.147`) | `0.769` |
| `deepseek/deepseek-v4.1-flash` | `104` | `90.2%` | `15.4%` | `1.11×` (`+0.148`) | **`1.78×`** (`+0.832`) | `0.789` |
| `qwen/qwen3.8-flash` | `102` | `90.9%` | `15.7%` | `1.08×` (`+0.115`) | **`1.82×`** (`+0.863`) | `0.685` |
| `openai/gpt-oss-120b (high)` | `116` | `77.2%` | `5.7%` | `0.98×` (`−0.031`) | **`1.66×`** (`+0.731`) | `0.707` |
| `openai/gpt-oss-20b (high)` *(weak)* | `102` | `25.6%` | `43.3%` | `0.95×` (`−0.066`) | `1.10×` (`+0.133`) | `0.052` |

- At `C = 8,008, s = 1`, all four strong models combined solved **`32/32` (`100.0%`)** with `0%` token caps.

#### Stages 2 & 3 — Clean `No-Tool` vs. `Unlimited-Tool` (`max_tokens = 65,536`, Zero Exclusions)
- **Standard random instances (`Stage 2`, `N = 237` pairs, `C ∈ {2,002, 8,008}`, `s = 2`):** Pooled `No-Tool` beat `Unlimited-Tool` **`80.6%` vs. `71.3%`** (`−9.3 pp`, discordant `47 vs. 25`, McNemar **`p = 0.0128`**), with `No-Tool >= Unlimited-Tool` on all 4 models (`qwen4-35b-a3b`: `84.7% → 61.0%`, `p = 0.0066`; at `C = 8,008`: `89.7% → 55.2%`, `p = 0.0063`).
- **Trap 1 — Natural Isolated Peak (`Stage 3`, `N = 236` pairs, `C = 2,002`, `s ∈ {2, 4}`):** Pooled dead tie (`66.5% vs. 66.1%`) masking a sharp **capability crossover**:
  - `qwen4-35b-a3b` harmed: `81.7% → 61.7%` (`p = 0.0169`)
  - `openai/gpt-oss-120b (high)` rescued: `38.3% → 60.0%` (`p = 0.0146`; at `s = 4`: `16.7% → 43.3%`, `p = 0.0386`)
  - `qwen3.8-flash` modestly helped (`71.4% → 76.8%`) while cutting 64k caps `29 → 2` and halving tokens (`65.5k → 24.1k`).
- **Trap 2 — Constructive Flat-Plateau Unlock (Stage 0.5 pilot, `N = 24` pairs/model):** Negative control (`92%–96%` in both arms across all 3 tested models; flat `x = 1` scores create no attractive decoy).
- **Trace-level audit of Unlimited-Tool spend:** Exposed three concrete behaviors: (1) Turn-1 zero-call stalls (`18.5%` on `qwen4`, `24.0%` on `deepseek`), (2) redundant mental simulation in English between tool calls, and (3) early stopping on `99.6th–99.95th` percentile local peaks.

#### Stage 4 — 5-Model Unfiltered Greedy Diagnostic (`N = 80`/model)
- All 4 strong models held `85%–100%` optimal accuracy across `0, 1, 2, 3+` greedy overrides with **`0.0%` greedy error matches** across all `73` combined Stage 1+4 errors.
- Weak `gpt-oss-20b` dropped in percentile rank (`0.81 → 0.72 → 0.69 → 0.64`) and leaned closer to greedy on **`38.5%`** of its `161` errors.

---

## 5. Methodology Notes, Confounds Caught & Invariants

A major asset of this project is the series of subtle LLM-evaluation confounds we detected and engineered out of the pipeline:

1. **Legacy 2024 Advisor-Prefix & Paired-Generator Bugs (Fixed in PRs #1–#2):** The 2024 `percent_chain_of_thought` manipulation fed a *flawed third-party `gpt-4-turbo` trace* (5/6 mis-scored candidates) into the evaluated model, confounding deference to a noisy advisor with own-compute scaling. A latent bug in `generate_dinner_parties.py` also copied original scores onto newly generated random rules.
2. **Analytical-Shortcut Trap in Linear Controls (Fixed in Phase 0):** Linear modular functions (`x += dx`) let models fold multi-cycle loops algebraically in flat ~200 tokens. Replaced with nonlinear branching AST transforms.
3. **Artificial Ceiling Confound (`4,096` and `20,000` Tokens — Fixed in v2/v3):** At `max_tokens = 20,000`, hard No-Tool cells suffered `33%–92%` empty-reply timeouts, creating an artificial sign reversal between All-Tasks and Both-Parsed comparisons. Standardized on `max_tokens = 65,536` for unconstrained runs and explicit shared token budgets (`B`) with a `512`-token no-reasoning forced-answer fallback on budgeted runs, always reporting All-Tasks metrics with zero exclusions.
4. **OpenRouter `reasoning.max_tokens` vs. `reasoning.effort` Artifact (Fixed in v2):** Passing `reasoning.max_tokens = 16,000` (mutually exclusive with `effort` on OpenRouter) silently left `openai/gpt-oss-120b` in low/default effort (`90–971` tokens), fabricating a fake "Effort Collapse" (`b_ops = −0.883`) that disappeared completely under `reasoning.effort = "high"` (`9.7k–22.2k` tokens, `5/5` optimal in calibration). `jstr/runner/openrouter.py` now applies model-aware reasoning parameters and logs them on every record.
5. **OpenRouter Multi-Provider Quantization Drift (`fp4` vs. `fp8` — Fixed in v3):** Our initial `v4.1-flash` check silently mixed `DeepInfra` (`fp8`) with a lower-precision provider (`fp4`), causing divergent reasoning style and accuracy. `jstr/runner/openrouter.py` and `parallel.py` now support strict `provider_prefs` pinning (e.g., `{"order": ["DeepInfra"], "allow_fallbacks": False}`) and log the serving `provider` on every single JSONL line (`960/960 DeepInfra`).
6. **Predictor Multicollinearity (`mean_executed_ops` vs. `steps_per_func` — Fixed in PR #32):** Because `mean_executed_ops ≈ (n/2) · ops_per_func(s)` scales with `n`, regressing on `log(2^n)` and `log(mean_executed_ops)` absorbed part of `n`'s effect into `b_ops` (`+0.963`) and pushed `b_C` down (`+0.041`). Regressing and plotting directly on the two **orthogonal manipulated knobs** (`2^n` and `steps_per_func` `s ∈ {1, 2, 4, 6}`) gives the clean, unconfounded exponents `b_s = +0.977` (`1.97×`) vs. `b_C = +0.181` (`1.13×`), `R² = 0.794`.
7. **Tool-Schema Chat-Template Mode Shift (Discovered in v3 Block 3 `s = 2`):** Passing `tools=[...]` switches `deepseek-v4.1-flash` out of its telegraphic RLVR mode into structured agentic prose even on zero-call runs (`+15–17.5 pp` at `s = 2, B = 8k`). **Methodological rule going forward:** Always evaluate tool effects both *within-schema* (varying tool verbosity/properties with identical `tools=[...]`) and against a **dummy-tool / inert-schema control** (passing a disabled/no-op tool schema so No-Tool shares the exact same chat template).
8. **Shared Token-Currency Accounting:** Tool outputs are counted directly against `total_token_budget` (`completion_tokens + estimated_tool_response_tokens`) so tool verbosity imposes a real, observable trade-off against internal thinking tokens.

### Authoring & Scientific Guardrails
- **Analysis Ladder Discipline:** Keep the paper strictly at **Level 1 (data)** and **Level 2 (patterns in the data)** until scaled evidence justifies Level 3–4 mechanistic claims.
- **No Unapproved Jargon:** Never coin or use shorthand like `"CoT-RASP"`, `"RASP-L"`, `"atomic ruler"`, bare `"exact"`, or generic `"2×2"` (name factors explicitly, e.g., `Cap Disclosure × Exploration Instruction`).
- **`paperkit` Approval Invariants:** Every text piece starts `approved: false` (rendered in vivid red `#ef4444` with zero `"UNAPPROVED"` text label); AI never flips `approved: true` and never writes into Andrew's `notes:` field.

---

## 6. Open Questions, Unanswered Questions & Parked Hypotheses

### 6.1 Immediate High-Priority Empirical Questions (Candidate Next Runs)
1. **What is the exact shape of the tool-cost curve, and how much of `s = 2` is the chat-template shift?**
   - Right now we only have 3 verbosity points (`~103`, `~450`, `~913` tok/call) at `N = 40` pairs on `s = 4, B = 12k`. A denser 6-point price ladder (`~100`, `~225`, `~350`, `~500`, `~700`, `~1,000` tok/call) plus a **dummy-tool control** (same `tools=[...]` schema, clearly marked unavailable / returns `{"error": "disabled"}`) will map the exact U-shaped trap minimum, tighten p-values from `0.039` to `< 0.005`, and cleanly decouple template framing from tool economics.
2. **Does *useful* tool verbosity rescue the mid-price trap, or does token overhead still hurt?**
   - In Block 3, `medium` (`~450` tok/call) was 100% pure junk boilerplate. If we replace the junk with a **matched `~450`-token step-by-step execution trace** (`f1: x=1->5, state={...}; f3: ...`)—giving the model genuine white-box state diagnostics for the exact same token price—does accuracy recover above `No-Tool`, or does the `~7.7k` token tax still sink it?
3. **Do the `5.4×` depth-vs-search-space slope ratio and the Mid-Price Tool Trap generalize across models and parameter scales?**
   - So far our v3 Binary `2^n` data is single-model (`deepseek-v4.1-flash`). Running `deepseek-v4-pro` (flagship frontier reasoning) alongside a parameter ladder (`qwen4-35b-a3b`, `openai/gpt-oss-120b (high)`, `openai/gpt-oss-20b (high)`, and optionally a smaller `8B–14B` open-weights reasoner) will show whether:
     - stronger models have an even flatter `b_C` or better price-aware tool abstention,
     - mid-size models fall harder into the mid-price trap, and
     - small models fail to abstain even at `Verbose` (`~913` tok/call).
4. **What search heuristics actually drive the `151×` speedup—and can we break them?**
   - Verbatim traces show `deepseek-v4.1-flash` using static dead-branch elimination, constant/parity invariants, and independent-component decomposition. We have not yet quantified *how often* each heuristic appears across all 200 Block 2 traces, nor tested **heuristic-breaking perturbations** (e.g., guaranteeing every branch is live, forcing full cross-key coupling so no invariant holds, or obfuscating variable names/control flow) to see if `tokens ∝ n^1.28` stays polynomial or snaps into an exponential cliff.

### 6.2 Deeper Unanswered Questions
- **Does `tokens ∝ n^1.28 · s^0.98` stay polynomial past `n = 14`?** At `n = 14, s = 6`, median spend reached `56.6k` (10% capped) and accuracy dipped to `70%`. Testing `n = 16, 18` at `s = 1, 2` (well below 64k) tests whether search effort remains linear in `n` at `2^18 = 262,144` subsets.
- **Online vs. Ex-Ante Tool Abstention:** On `s = 4 Verbose`, `31/40` runs made `0` tool calls—meaning the model decided to abstain *purely from the prompt's worked example and explicit token-cost math*, without ever experiencing a verbose call! What happens if we hide the example tool output size (forcing the model to discover the verbosity on Call 1)?
- **Context Pollution vs. Pure Budget Tax:** On `s = 4 Medium`, active runs (`0/24`) spent `5.1k` thinking + `7.7k` tool output. Does a `No-Tool` run given only `5.1k` thinking tokens also score `0%`, or does `7.7k` of junk boilerplate in the context *additionally* degrade reasoning quality beyond raw token depletion? (A cheap matched-budget `No-Tool` control at `B = 5,100` directly separates budget depletion from context distraction!)
- **Cross-Domain Transfer:** Would an isomorphic non-code domain (e.g., Chemical Reaction Networks or Boolean Circuit Switches) yield the same `b_s >> b_C` ratio and mid-price tool trap, proving the findings aren't specific to Python code comprehension?

### 6.3 Parked Level 3–4 Theoretical Possibilities (Not Yet Claimed in Paper)
*Documented in `paper/INSIGHTS.md` and `paper/OUT_OF_SCOPE.md`:*
- **Tool-Induced Cognitive Offloading / White-Box Reading Hypothesis:** Thinking through the evaluation functions statically reveals global structure that prunes `2^n`, whereas black-box oracle calls encourage local hill-climbing and premature satisficing.
- **Proposal-Limited vs. Verification-Limited Failure Taxonomy:** Separating tasks where the model considers `S*` in CoT but mis-scores it from tasks where it never proposes `S*`.
- **Endogenous Within-Trace Optimizer's Curse (Smith & Winkler 2006):** Noisy mental scoring across `M` candidates in a finite budget causing argmax selection bias.
- **Circuit-Expressivity / Transformer Architecture Link:** Mapping empirical scaling onto fixed-depth/width transformer bounds (`RASP-L`, `C-RASP`, iso-parameter depth-vs-width causal tests like `Minitron-4B-Depth` vs. `Width` on RunPod).
- **Erotetic Theory of Reasoning (Richardson et al., ICLR 2026):** Multi-input focal-world collapse analog.

---

## 7. Paper Workflow & Repository Map

### 7.1 Approval-Gated Paper System (`paperkit/`)
- **Source of truth:** `paper/content.yaml` (`51` approval-gated pieces: `3` metadata items, `10` section headers, `38` content blocks) + `paper/outline.yaml` (ordering and `default` / `main_only` layouts).
- **CLI commands:**
  - `python3 -m paperkit check` — validates YAML schema, IDs, and outline references.
  - `python3 -m paperkit status` — regenerates `paper/PROSE_STATUS.md` (`0/51` approved).
  - `python3 -m paperkit build --review` — builds `paper/paper_draft.html` with all unapproved text rendered in `#ef4444` red + subtle red left-margin chevron `▸` (and zero `"UNAPPROVED"` label).
  - `python3 -m paperkit build --approved-only` — renders only approved pieces for final export.
- **Active Figures (11 total):**
  - **Main Paper (6):** `v3_fig1_task_and_protocol.png`, `v3_fig2_raw_scaling_slopes.png`, `v3_fig3_single_eval_and_efficiency.png`, `v3_fig4_20cell_heatmaps.png`, `v3_fig5_mid_price_tool_trap.png`, `v3_fig6_budget_checks.png`.
  - **Appendix A (1):** `v3_figA1_greedy.png`.
  - **Appendix B — `C(n, k)` Cross-Model (4):** `v2_fig1_elasticities_and_grid.png`, `v2_fig2_tool_crossover.png`, `v2_fig3_token_scaling_surface.png`, `v2_fig4_greedy_diagnostics.png`.

### 7.2 Active Codebase Map
- `jstr/tasks/python_binary.py` — Active v3 Binary `2^n` generator, exact `O(2^n)` solver, single-eval probe, Protocol A/B prompt builders, and verbosity formatter.
- `jstr/tasks/python_subset.py` — Phase 2 `C(n, k)` generator + Trap 1 (Isolated Peak) & Trap 2 (Flat-Plateau Unlock).
- `jstr/runner/openrouter.py` & `jstr/runner/parallel.py` — Concurrent resume-safe OpenRouter runner with hard USD budget caps, `provider_prefs` pinning, model-aware reasoning params, shared token-budget tool loop, and `512`-token forced-answer fallback.
- `jstr/analysis/v3_figures.py` & `jstr/analysis/v2_figures.py` — Reproducible 300-DPI figure generators.
- `paperkit/` — Approval-gated YAML-to-HTML manuscript compiler.
- `tests/` — Automated pytest suite (`44/44` tests passing), covering generators, exact solvers, methodology invariants, parallel runner, and `paperkit`.

---

## 8. Detailed Cost Estimates for the Next 4 Ideas

All estimates below are anchored to **measured OpenRouter unit costs** from our actual logs:
- **`deepseek/deepseek-v4.1-flash` (`DeepInfra fp8`):** `$0.00048/eval` (Block 1), `$0.0106/eval` (Block 2 unconstrained), `$0.0064/eval` (Block 3 `s = 4, B = 12k`), `$0.0047/eval` (Block 3 `s = 2, B = 8k`).
- **`deepseek/deepseek-v4-pro`:** `$0.0031/eval` (Block 1), `$0.0684/eval` (Block 2 unconstrained), `~$0.029/eval` (Block 3 `B = 12k`; `$0.0205/eval` measured at `B = 8k`).
- **`qwen/qwen4-35b-a3b`:** `$0.0080/eval` (unconstrained grid), `~$0.007/eval` (budgeted `B = 12k`).
- **`openai/gpt-oss-120b (high)`:** `$0.0103/eval` (unconstrained grid), `~$0.014/eval` (budgeted `B = 12k`, higher prompt tokens on active calls).
- **`openai/gpt-oss-20b (high)`:** `$0.0090/eval` (unconstrained grid), `~$0.008/eval` (budgeted `B = 12k`).
- **`qwen/qwen3.8-flash`:** `$0.0154/eval` (unconstrained grid), `~$0.010/eval` (budgeted `B = 12k`).

*(Includes a `~15%` safety buffer for variance in multi-turn prompt accumulation.)*

### Idea 1: High-Resolution U-Shaped Tool-Cost Curve + Dummy-Tool & Context-Depletion Controls
*Goal: Pin down the exact U-shaped trap curve on `deepseek-v4.1-flash` (`n = 12, s = 4, B = 12,000`), cleanly separate chat-template framing via a dummy-tool arm, and test whether `Medium`'s `0/24` active collapse is pure thinking-token starvation vs. junk-context distraction.*

- **Arms (8 total):**
  1. `No-Tool` (`B = 12k`) — baseline (40 already run; add 40 fresh for `N = 80` pairs)
  2. `Dummy-Tool` (`B = 12k`, identical `tools=[...]` schema, inert/disabled) — isolates template shift cleanly
  3. `No-Tool Matched-Budget` (`B = 5,100` tokens, matching `Medium` active thinking spend) — separates raw budget loss from junk-context distraction
  4. **6-point verbosity ladder** (`~100`, `~225`, `~350`, `~500`, `~700`, `~1,000` tok/call) — reuse existing 40 pairs at `~103 / ~450 / ~913` or run a clean fresh `N = 60–80` paired sweep across all 8 arms.
- **Lean option (`N = 50` pairs × `8` arms = `400` evals):** **`~$2.60 – $3.20`** (runtime ~10 min parallel).
- **Full high-power option (`N = 80` pairs × `9` arms = `720` evals, plus `N = 80` Dummy-Tool at `s = 2, B = 8k` = `800` evals total):** **`~$5.20 – $6.20`** (runtime ~15–20 min parallel).

### Idea 2: Useful vs. Junk Verbosity at Matched Token Price (`~450` tok/call)
*Goal: Test whether the Mid-Price Tool Trap (`Medium: 10.0%`, `0/24` active) is caused purely by token cost or by useless boilerplate—by comparing pure-junk `Medium` (`~450` tok/call) against a **Useful Execution Trace** tool returning step-by-step `(x, state)` transitions per function at the exact same `~450` tokens/call (plus optionally a `~913`-tok rich diagnostic vs. `Verbose` junk).*

- **Arms at `n = 12, s = 4, B = 12,000`:** `No-Tool`, `Dummy-Tool`, `Medium-Junk (~450)`, `Medium-UsefulTrace (~450)`, `Verbose-Junk (~913)`, `Verbose-UsefulTrace (~913)`.
- **Lean option (`N = 60` pairs × `4` core arms = `240` evals, reusing `No-Tool`/`Medium-Junk` or running fresh):** **`~$1.60 – $2.20`**.
- **Full option (`N = 80` pairs × `6` arms = `480` evals, fresh paired seeds for `>90%` power on `±15 pp` difference):** **`~$3.20 – $4.00`**.

### Idea 3: `deepseek-v4-pro` + Multi-Model Parameter Ladder (v3 Binary `2^n`)
*Goal: Establish cross-model and scale generality directly on the v3 Binary `2^n` benchmark—bringing `deepseek-v4-pro` into the main paper and mapping how scaling exponents (`b_s`, `b_C`), search efficiency (`~3.4n`), and the Mid-Price Tool Trap vary across model size and family.*

Per-model cost for a **Compact v3 Battery** (`40` Block 1 manual evals + `100` Block 2 20-cell grid [5/cell] + `160` Block 3 `s = 4, B = 12k` [40 pairs × 4 arms] = `300` evals/model) vs. **Full v3 Battery** (`80` Block 1 + `200` Block 2 [10/cell] + `240` Block 3 [60 pairs × 4 arms] + `80` Block 5 greedy = `600` evals/model):

| Model | Role / Scale | Compact Battery (`300` evals) | Full Battery (`600` evals) |
| :--- | :--- | :---: | :---: |
| `deepseek/deepseek-v4-pro` | Flagship frontier reasoning | `~$11.50 – $13.50` | `~$22.00 – $26.00` |
| `openai/gpt-oss-120b (high)` | Large open MoE (`120B`) | `~$3.30 – $4.00` | `~$6.20 – $7.50` |
| `qwen/qwen4-35b-a3b` | Mid-size sparse MoE (`35B` / `3B` active) | `~$2.00 – $2.50` | `~$3.80 – $4.60` |
| `qwen/qwen3.8-flash` | Fast budget-aware Qwen family | `~$3.20 – $3.90` | `~$6.00 – $7.20` |
| `openai/gpt-oss-20b (high)` | Smaller open reasoner (`20B`) | `~$2.20 – $2.70` | `~$4.20 – $5.00` |
| **All 5 models combined** | **Full parameter & family ladder** | **`~$22 – $27`** | **`~$42 – $50`** |

*(Note: For `deepseek-v4-pro`, we should run a `$0.50` provider-pinning check first so Block 2 avoids the `13k` endpoint cap seen on a few `v3_binary_check` calls.)*

### Idea 4: Static-Heuristic Audit & Perturbation Suite ("How Does It Get a `151×` Speedup?")
*Goal: Uncover *how* `deepseek-v4.1-flash` solves `2^14 = 16,384` subsets in `~47` manual-eval equivalents—first by auditing the 200 existing traces, then by running controlled generator perturbations that systematically strip away each candidate shortcut.*

- **Stage 4A — Automated + LLM-Assisted Trace Taxonomy on Existing 200 Block 2 Traces:**
  - Pure Python regex/structural parser + manual inspection: **`$0.00`**.
  - Optional LLM classifier over `200` traces (`~25k` input tokens each on a cheap Flash model): **`~$0.60 – $1.00`**.
- **Stage 4B — Controlled Generator Perturbations (`deepseek-v4.1-flash`, `n ∈ {7, 8, 10, 12, 14}`, `s = 2`):**
  1. `No-Dead-Branches` (require every `if` condition to evaluate both `True` and `False` across reachable subsets — kills constant/dead-branch elimination).
  2. `Dense-Coupling` (every function reads and mutates shared numeric + boolean keys — kills independent-component decomposition).
  3. `Obfuscated-Control-Flow` (semantically identical functions rewritten to hide obvious parity/sign invariants).
  4. `Large-n Stress Test` (`n ∈ {16, 18}` at `s = 1, 2` — checks if `n^1.28` stays polynomial at `2^18 = 262,144` subsets).
- **Lean option (`4` conditions × `5` sizes × `10` tasks = `200` evals):** **`~$2.20 – $3.00`**.
- **Full option (`4` conditions × `5` sizes × `20` tasks + `s = 4` slice = `500` evals, plus `100` evals on `deepseek-v4-pro`):** **`~$5.50 – $12.50`** (`$5.50` Flash-only; `+$7.00` with `v4-pro` spot-check).

### Summary Budget Table (All 4 Ideas vs. `~$92` Remaining Balance)

| Idea | Lean Scope | Full Paper-Grade Scope |
| :--- | :---: | :---: |
| **1. Fine-Grained U-Curve + Dummy-Tool & Context Controls** | `$2.60 – $3.20` | `$5.20 – $6.20` |
| **2. Useful vs. Junk Verbosity (Matched `~450` tok/call)** | `$1.60 – $2.20` | `$3.20 – $4.00` |
| **3. `deepseek-v4-pro` + 4-Model Parameter Ladder** | `$22.00 – $27.00` | `$42.00 – $50.00` |
| **4. Heuristic Trace Taxonomy + Perturbation Suite** | `$2.20 – $3.50` | `$5.50 – $12.50` |
| **Combined Total (All 4 Ideas)** | **`~$28 – $36`** | **`~$56 – $73`** |

All four ideas—even at **full paper-grade sample sizes**—fit comfortably inside the `~$92` remaining OpenRouter balance, leaving `$20–$35` in reserve for any surprise follow-up ablations or camera-ready checks.
