# JSTR Initial Pilot Sweep: Just-the-Facts Report

- **Date:** 2026-12-09
- **Suite:** `results/pilot_suite.jsonl` (seed `42`, **214 prompts** across 4 organisms + Tool-Offload `c->1` + Chemical Reaction transfer slice)
- **Regimes Evaluated:** **7 full runs (1,498 total model evaluations)** via OpenRouter
- **Total Pilot Sweep Spend:** **\$2.88** (plus ~\$0.40 on pre-sweep diagnostics; total session spend ~\$3.30, well under the \$10 cap)
- **API Errors:** 4 transient errors out of 1,498 calls (`gemini-2.5-flash-lite` direct: 210/214 valid; all other 6 runs: 214/214, 0 errors)
- **Summary Plot:** [`paper/figures/pilot_results.png`](./figures/pilot_results.png) | **Raw Summary JSON:** [`paper/figures/pilot_summary.json`](./figures/pilot_summary.json)

---

## 1. Headline Numbers Table

| Model / Regime | Spend | Match-$k$ (`k=2/3/4`) | $S_5$ (`L=4/12/24`) | Zebra 4×4 (`B=0` vs `B>=1`) | Zebra Tokens (`B=0` vs `B>=1`) | TP Mod (`d=1/2/4/8`) | TP Frust (`d=1/2/4/8`) | TP Frust `rho_greedy` (`d=1/2/4/8`) | Tool Offload (`No -> Yes`) | Py vs Chem Transfer | `Recall@Trace -> Exact` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3.7-flash` (direct) | \$0.004 | `0.30 / 0.00 / 0.00` | `0.40 / 0.30 / 0.20` | `0.00 vs 0.00` *(cell 0.36 vs 0.02)* | `134 vs 249` | `0.62 / 0.50 / 0.25 / 0.75` | `0.00 / 0.00 / 0.00 / 0.25` | `-1.55 / -1.17 / -1.77 / -1.53` | `0.12 -> 0.00` | `0.08 vs 0.17` | `0.05 -> 0.07` |
| `gemini-2.5-flash-lite` (direct) | \$0.012 | `0.20 / 0.00 / 0.00` | `0.30 / 0.00 / 0.30` | `0.00 vs 0.00` *(cell 0.33 vs 0.30)* | `111 vs 111` | `0.25 / 0.38 / 0.62 / 0.75` | `0.00 / 0.00 / 0.00 / 0.25` | `-1.79 / -1.02 / -1.04 / -0.77` | `0.12 -> 0.00` | `0.08 vs 0.00` | `0.02 -> 0.03` |
| `claude-haiku-5.5` (direct) | \$0.020 | `0.60 / 0.10 / 0.00` | `0.00 / 0.20 / 0.10` | `0.00 vs 0.00` *(cell 0.48 vs 0.26)* | `183 vs 189` | `0.62 / 0.62 / 0.88 / 0.75` | `0.00 / 0.00 / 0.00 / 0.00` | `-1.61 / -1.10 / -0.75 / -1.34` | `0.00 -> 0.38` | `0.00 vs 0.08` | `0.00 -> 0.02` |
| `gemini-2.5-flash-lite` (`B=2048`) | \$0.315 | `0.90 / 0.20 / 0.00` | `0.50 / 0.70 / 0.30` | **`0.50 vs 0.00`** *(cell 0.57 vs 0.19)* | `4808 vs 3259` | `1.00 / 0.88 / 0.88 / 0.88` | `0.50 / 0.25 / 0.00 / 0.25` | `-0.10 / -0.18 / -1.27 / -3.10` | `0.12 -> 0.12` | `0.25 vs 0.33` | `0.35 -> 0.22` |
| `qwen3.7-flash` (`B=2048`) | \$0.141 | `1.00 / 0.90 / 0.00` | `0.90 / 1.00 / 1.00` | **`0.92 vs 0.58`** *(cell 0.99 vs 0.58)* | `3715 vs 6746` | `1.00 / 1.00 / 1.00 / 1.00` | `0.25 / 0.50 / 0.12 / 0.25` | `-1.33 / -0.97 / -3.60 / -4.73` | `0.19 -> 0.25` | `0.21 vs 0.50` | `0.40 -> 0.25` |
| `claude-haiku-5.5` (`B=2048`) | \$0.185 | `1.00 / 1.00 / 0.90` | `1.00 / 1.00 / 1.00` | `1.00 vs 1.00` | `1426 vs 2469` | `1.00 / 1.00 / 1.00 / 1.00` | `1.00 / 0.88 / 0.88 / 1.00` | `1.00 / 0.97 / 0.91 / 1.00` | `0.94 -> 0.75` | `0.96 vs 0.92` | `0.87 -> 0.88` |
| `claude-sonnet-5.5` (`B=2048`) | \$2.269 | `1.00 / 1.00 / 0.90` | `1.00 / 1.00 / 1.00` | `1.00 vs 1.00` | `915 vs 1766` | `1.00 / 1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00 / 1.00` | `1.00 -> 1.00` | `1.00 vs 1.00` | `0.98 -> 0.98` |

---

## 2. Facts by Hypothesis (Confirmations, Surprises, & Measurement Issues)

### H3 — Iso-Grid 4×4 Zebra Split (`backtracks = 0` vs `backtracks >= 1`): **Strongly Confirmed**
- Holding grid size strictly fixed at **4×4** and clue count at **11–12**, every reasoning model showed a sharp separation between AC-3 propagation (`B=0`) and irreducible branching (`B>=1`):
  - **Accuracy cliff (mid-tier models):** `gemini-2.5-flash-lite` dropped **50% $\to$ 0%** (cell accuracy 57% $\to$ 19%); `qwen3.7-flash` dropped **92% $\to$ 58%** (cell accuracy 99% $\to$ 58%).
  - **Token-cost jump (even at 100% ceiling):** `claude-sonnet-5.5` spent **1.93×** more tokens on `B>=1` than `B=0` (**1,766 vs 915**); `claude-haiku-5.5` spent **1.73×** more (**2,469 vs 1,426**); `qwen3.7-flash` spent **1.82×** more (**6,746 vs 3,715**).
  - **Direct ($T=0$) cell accuracy:** `claude-haiku-5.5` (**48% vs 26%**) and `qwen3.7-flash` (**36% vs 2%**) split even without CoT.
  - **Ceiling note:** 4×4 is saturated (100%) for Haiku 5.5 and Sonnet 5.5; full paper needs **5×5 and 6×6** fixed-grid pairs to observe their accuracy cliffs.

### Organism 1 (Match-$k$) & Organism 2 ($S_5$ Depth): **Strongly Confirmed**
- **Single-pass ($T=0$) width cliff at $k=2 \to k=3$:** `claude-haiku-5.5` (`60% -> 10% -> 0%`), `qwen3.7-flash` (`30% -> 0% -> 0%`), `gemini-2.5-flash-lite` (`20% -> 0% -> 0%`).
- **CoT (`B=2048`) $k=3 \to k=4$ cliff:** `qwen3.7-flash` solved `k=2` (100%) and `k=3` Set (90% — empirically demonstrating the pair-and-lookup CoT collapse!) and then collapsed to **0% at $k=4$**. `gemini-2.5-flash-lite` went `90% -> 20% -> 0%`.
- **Direct $S_5$ vs CoT $S_5$:** All three direct models sat near random chance (`20%` = 1/5) across $L=4,12,24$, whereas CoT jumped `qwen3.7-flash`, `claude-haiku-5.5`, and `claude-sonnet-5.5` to **90–100%** across all $L \le 24$.

### H1 — 2D Transform Portfolio Frontier & Multi-World Collapse: **Mixed / Revealed a Benchmark Design Bug**
- **What confirmed:**
  - **Frustration cliff:** On `direct`, all 3 models solved modular `d=1..8` at **25–88%** (`rho_greedy` 0.72–0.98) yet got **0%** on frustrated `d=1,2,4`. Under `B=2048`, `gemini-2.5-flash-lite` and `qwen3.7-flash` stayed at **88–100%** on modular while collapsing in `rho_greedy` across `c_depth` on frustrated (`gemini`: `-0.10 -> -0.18 -> -1.27 -> -3.10`; `qwen3.7`: `-1.33 -> -0.97 -> -3.60 -> -4.73`).
  - **Token multiplication on frontier models:** Even at 100% accuracy, `claude-sonnet-5.5` used **6–8× more tokens** on frustrated (`1,247 -> 1,472 -> 1,618 -> 1,725`) than modular (`199 -> 198 -> 195 -> 222`).
  - **Multi-world collapse (`c_worlds = 2, 4`):** Going from `w=1 -> w=2,4` at `c_depth=2` dropped `qwen3.7-flash` from **50% $\to$ 0% / 0%**, `gemini-2.5-flash-lite` from **25% $\to$ 0% / 12.5%**, and caused `claude-sonnet-5.5`'s *only* Transform Portfolio miss (`w=4: 87.5%`).
- **What did *not* confirm (important design bug caught by pilot!):**
  - The AIC/BIC fit favored additive over multiplicative (`ΔBIC < 0`) because our **modular (`frust=0`) transforms were pure linear additions** (`x += dx`), which fold analytically to $x_0 + c_{\text{depth}} \sum dx_i$ in $O(1)$ without simulating $c_{\text{depth}}$ steps! Thus the top-left corner (`N_eff=1, high c_depth`) had effective evaluation depth $c=1$, not $c=8$. **Fix for next iteration:** make the $N_{\text{eff}}=1$ column **nonlinear/state-dependent** (so single-candidate evaluation genuinely requires $c_{\text{depth}}$ serial steps even when $\Delta_{\text{greedy}} = 0$).
  - Also, `num_items=8, set_size=3` ($\binom{8}{3}=56$) is too easy for Haiku 5.5 (88–100%) and Sonnet 5.5 (100%); full paper needs `num_items=10..12, set_size=4` ($\binom{10}{4}=210$, $\binom{12}{4}=495$).

### H2 — Within-Trace Optimizer's Curse: **Partially Confirmed + Regex Bug Identified**
- **Confirmed (`recall@trace >> exact_optimal`):** On frustrated Transform Portfolio, `gemini-2.5-flash-lite` generated $S^*$ in **35%** of traces but only selected it in **22%** (11 `optimizers_curse` events); `qwen3.7-flash` generated $S^*$ in **40%** of traces but only selected it in **25%** (5 `optimizers_curse` events).
- **Measurement bug caught:** `post_decision_surprise` came out artificially negative (`-12` to `-37`, even on 98%-accurate `claude-sonnet-5.5`!) because `trace_audit.py`'s regex captured intermediate loop-1/loop-2 state values right after a candidate tuple instead of the candidate's final stated score. **Do not report `Surprise` or `MAE` from this regex until upgraded to an end-of-block parser / LLM-extractor!**

### H6 — Tool-Offload (`c -> 1`) & Chemistry Transfer: **Informative Surprise (Shape B!)**
- **Tool-Offload (`c -> 1`, capped at 12 calls):**
  - On **`claude-haiku-5.5 (direct)`**, tool offload lifted exact optimal from **0% $\to$ 37.5%** (`rho_greedy`: `-1.04 -> -0.51`).
  - On **`gemini-2.5-flash-lite (B=2048)`**, the model used **all 12 tool calls** on 7/8 instances yet stayed flat at **12.5% $\to$ 12.5%** (`rho_greedy`: `-2.18 -> -1.88`)! On **`qwen3.7-flash (B=2048)`**, it lifted only modestly (**18.8% $\to$ 25.0%**).
  - **Interpretation (matches Pre-Registered H6 Shape B):** For weaker models, burning 12 exact oracle calls on greedy/adjacent subsets still fails to find $S^*$—meaning **search-policy / proposal collapse ($N_{\text{eff}}$)** is a binding bottleneck *alongside* evaluation depth ($c$).
- **Chemistry Transfer:** Reproduced the exact same performance band across all models (`claude-sonnet-5.5`: `100% vs 100%`; `claude-haiku-5.5`: `96% vs 92%`; `gemini-2.5-flash-lite`: `25% vs 33%`; `qwen3.7-flash`: `21% vs 50%`, where verbose Python traces hit the 8,192-token limit more often than concise Chemistry traces).

### H4 — Structured Error Concentration
- On `claude-sonnet-5.5 (B=2048)`, **100% of its 2 errors** across all 214 prompts were predicted structured collapses (`1 greedy_collapse`, `1 near_set_trap`, `0 incoherent`).
- On weaker models (`qwen3.7-flash` `B=2048`: 53 `incoherent` from 8,192-token truncation; `gemini-2.5-flash-lite` `B=2048`: 24 `incoherent`), raw token-cap truncation accounted for a large share of errors, lowering `structured_error_share` to `0.21–0.42`.
