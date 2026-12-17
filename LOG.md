# JSTR Experiment Log (`LOG.md`)

Chronological ledger of every experimental sweep run in the JSTR project—preserving exact sample sizes, API spend, key findings, confounds caught, and why we transitioned between formulations. All raw lossless JSONL traces remain archived locally under `results/` (gitignored).

---

## Summary Table of All Historical Runs

| Date | Run Dir (`results/`) | Task Formulation | Models | Evals | Spend | Status / Role |
|---|---|---|---:|---:|---:|---|
| 2024 | *(legacy repo data)* | Dinner Party (`C(n, k)`) + Set card game | GPT-4-turbo, Claude, etc. | *(archived)* | — | Legacy prototype; exposed advisor-prefix confound & paired-generator bug (fixed in PRs #1–#2) |
| 2026-12-09 | `pilot_v1/` | Multi-domain prototype (Match-k, S5, Zebra, TransformPortfolio) | `gemini-2.5-flash-lite`, `qwen3-32b` | 460 | \$0.35 | Archived prototype; surfaced linear-shortcut bug in modular controls |
| 2026-12-09 | `pilot_v2/` | Multi-domain prototype (fixed nonlinear `osc` controls) | `claude-haiku-5.5`, `claude-sonnet-5.5`, `gemini-2.5-flash-lite`, `qwen3.7-flash` | 1,498 | \$2.94 | Archived prototype; surfaced scratchpad-vs-answer gap & alphabetical tool brute-forcing |
| 2026-12-10 | `pysub_pilot/` | Python `C(n, k)` random AST + `state` dict (`max_tokens = 4,096`, `cap12` vs unbounded) | `claude-haiku-5.5`, `claude-sonnet-5.5`, `gemini-2.5-flash-lite`, `qwen3.7-flash` | 240 | \$2.13 | Archived sanity pilot; revealed 4k ceiling was far too low for CoT models |
| 2026-12-10 | `model_select_check/` | Python `C(n, k)` (`max_tokens = 20,000`, 8 tasks × 2 arms) | `qwen4-35b-a3b`, `deepseek-v4.1-flash`, `gpt-oss-120b`, `qwen3.7-flash` | 32 | \$0.13 | Selected open-weights models returning full raw `<think>` traces |
| 2026-12-10 | `qwen4_deep/` | Python `C(n, k)` (`max_tokens = 20,000`, 3×3 grid + anytime truncation + tool arms) | `qwen/qwen4-35b-a3b` | 616 | \$1.02 | Archived 20k pilot; first discovery of `b_ops >> b_C` & tool accuracy drop |
| 2026-12-11 | `qwen4_highpower/` | Python `C(n, k)` (`max_tokens = 20,000`, `N=597` pairs `No-Tool` vs `cap12` + `N=299` unbounded) | `qwen/qwen4-35b-a3b` | 1,587 | \$7.41 | Archived 20k pilot; revealed All-Tasks vs Both-Parsed sign reversal from 20k timeouts |
| 2026-12-11 | `replication/` | Python `C(n, k)` (`max_tokens = 20,000`, `reasoning.max_tokens = 16,000`) | `deepseek-v4.1-flash`, `qwen3.8-flash`, `gpt-oss-120b`, `gpt-oss-20b` | 2,465 | \$4.00 | Archived 20k pilot; later audit exposed `gpt-oss-120b` low-effort API parameter artifact |
| 2026-12-11 | `qwen4_tool_2x2/` | Python `C(n, k)` (`max_tokens = 20,000`, Cap Disclosure × Exploration Instruction, `N=150` pairs) | `qwen/qwen4-35b-a3b` | 448 | \$2.21 | Archived 20k pilot; showed tripling calls (2.8→9.4) still lost to No-Tool under `cap12` |
| 2026-12-15 | `v2_stage0_calibration/` | **Clean v2** calibration (`max_tokens = 65,536`, `effort="high"` for `gpt-oss`, `512`-tok fallback) | `qwen4`, `deepseek-v4.1`, `gpt-oss-120b`, `gpt-oss-20b` | 18 | \$0.22 | Verified `gpt-oss-120b` jumped from 90–971 to 9.7k–22.2k toks (5/5 exact); fixed 20k timeouts |
| 2026-12-15 | `v2_pilot_traps_and_retarget/` | **Clean v2** Stage 0.5 pilot (`C=8,008`, `s=6`, Trap 1 Isolated Peak, Trap 2 Flat-Plateau Unlock) | `qwen4`, `deepseek-v4.1`, `gpt-oss-120b`, `gpt-oss-20b` | 380 | \$4.70 | Retargeted difficulty; showed Trap 2 was a negative control (`92%–96%` both arms) |
| 2026-12-15–16 | `v2_64k/` | **Clean v2 Full Sweep** (`C(n, k)` up to `8,008`, `s ∈ {1,2,4,6}`, `No-Tool` vs `Unlimited-Tool`, Trap 1, Stage 4 Greedy) | `qwen4-35b-a3b`, `deepseek-v4.1-flash`, `qwen3.8-flash`, `gpt-oss-120b (high)`, `gpt-oss-20b (high)` | **2,047** | **\$31.04** | **Complete Clean v2 `C(n, k)` dataset** (superseded going forward by v3 Binary `2^n` pivot) |
| 2026-12-16 | `v3_binary_check/` | **v3 Binary `2^n` Check** (Manual-Eval cal + Unconstrained `2^8..2^14 × s=1..4` + Budgeted `B=8k` tool verbosity) | `deepseek/deepseek-v4-pro` | 46 | \$1.24 | Confirmed `100%` single-eval (`690→1,555` toks), `b_C=-0.012 / b_ops=+0.828`, `terse 50% > notool 33% > verbose 17%`, but 7/12 unconstrained hit 64k/13k caps |
| 2026-12-16 | `v3_binary_check_v41_flash/` | **v3 Binary `2^n` Check** (same 46-eval check) | `deepseek/deepseek-v4.1-flash` | 46 | \$0.22 | Much cleaner & 5.6× cheaper: `100%` single-eval (`267→1,276` toks), `0` caps on grid, `b_C=+0.023 / b_ops=+1.019 (R²=0.768)`; caught OpenRouter `fp4` vs `fp8` provider routing confound (fixed by pinning `DeepInfra fp8`) |
| 2026-12-16 | `v3_binary_v41_flash/` | **v3 Full Binary `2^n` Study** (5 blocks: 80 manual-eval probes + 200-eval 20-cell `2^7..2^14 × s=1..6` grid + 480 budgeted `No-Tool/terse/medium/verbose` + 120 feasible/infeasible + 80 greedy) | `deepseek/deepseek-v4.1-flash` (`DeepInfra fp8` 960/960) | **960** | **\$5.77** | **0/960 errors!** `80/80` single-eval (`~14.6` tok/op); `b_C=+0.041 (1.03×)` vs `b_ops=+0.963 (1.95×)`, `R²=0.819`, `~3.4n` equiv manual evals; **U-shaped Mid-Price Tool Trap** at `s=4, B=12k` (`NT 30%`, `terse 27.5%`, **`medium 10.0% [p=0.0386, 0/24 active]`**, `verbose 22.5% [0/9 active, 9/31 declined]`); rational demand decay `72.4→12.8→1.9` calls |
| 2026-12-16 | `v3_followups/` | **Draft-2 follow-ups** (pre-registered: 1,080-run tool-price replication + 120-run uncharged-filler amendment arm + 65-run large-n test; exploratory: 40-trial calibration, 100-instance grid and 240-run tool-price slice per extra model) | `deepseek-v4.1-flash` (DeepInfra fp8), `qwen4-35b-a3b` (AkashML fp8), `qwen3.8-flash` (Alibaba), `gpt-oss-120b` high (DeepInfra/Crusoe bf16) | 2,445 | \$16.15 | H1 confirmed (44%→28% at 360 tok/call, p=0.005), H2 not (no U-shape); power law beats exponential on held-out n=16–24 (MSE 0.117 vs 0.150) but not decisively; cross-model grids in Appendix B |
| **Total** | **15 archived directories** | | | **13,288** | **\$79.53** | All raw JSONL preserved under `results/` |

---

## Detailed Chronological Notes & Key Takeaways

### Phase 0 — Legacy 2024 JSTR & Multi-Domain Prototype (`pilot_v1`, `pilot_v2`; 1,958 evals, \$3.29)
- **What we tested:** Dinner Party guest selection, Set / Match-k cards, `S_5` single-symbol permutation tracking, Zebra puzzles, and a planted-template `TransformPortfolio` Python domain.
- **Key findings:**
  - Direct (no-CoT) models collapsed on Match-3 (`k=2→3`); `qwen3.7-flash` solved 90% of triples with CoT and dropped to 0% on quadruples while holding 90%–100% on 24-step `S_5`.
  - Scratchpad-vs-final-answer gap: `qwen3.7-flash` wrote down `S*` in CoT on 60% of frustrated Python tasks yet submitted it only 25% of the time.
  - `gemini-2.5-flash-lite` made 12/12 syntactically valid tool calls but brute-forced alphabetically (`['f1','f2','f3']`, `['f1','f2','f4']`, ...).
- **Why we moved on:** Planted synergy templates (`prime`/`catalyst`/`hazard`) felt contrived, and multi-domain breadth diluted focus. Pivoted to a single uncontrived random AST Python function-subset domain with shared `state` dict.

### Phase 1 — Python `C(n, k)` 20k-Ceiling Pilots (`pysub_pilot`, `qwen4_deep`, `qwen4_highpower`, `replication`, `qwen4_tool_2x2`; 5,388 evals, \$16.90)
- **What we tested:** Uncontrived random AST Python functions (`x = 1`, `state` dict with numeric/bool keys, 4 minimal filters) at `max_tokens = 20,000` (`reasoning.max_tokens = 16,000` in `replication`).
- **Key findings:**
  - First observed `b_ops >> b_C` (6.4×–8.5× elasticity ratio across Qwen4, Qwen3.8, DeepSeek).
  - Observed a sign reversal on `qwen4-35b-a3b` (`N = 597` pairs): `cap12` *helped* All Tasks (`63.7% → 68.3%`) by preventing 20k timeouts, while *hurting* Both-Parsed runs (`88.8% → 80.2%`, `p = 0.00027`).
  - Cap Disclosure × Exploration Instruction (`N = 150` pairs) tripled calls (`2.83 → 9.36`) yet all 4 `cap12` cells still lost to No-Tool on finished runs (`p = 0.007–0.035`).
- **Critical confounds caught (why all 20k runs were retired):**
  1. `max_tokens = 20,000` caused 33%–92% empty-reply timeouts on hard No-Tool cells, creating selection bias in Both-Parsed comparisons.
  2. Passing `reasoning.max_tokens = 16,000` to `openai/gpt-oss-120b` silently left it in low/default effort (`90–971` tokens), fabricating an artificial "Effort Collapse" that vanished completely under `reasoning.effort = "high"`.

### Phase 2 — Clean v2 `C(n, k)` Full Sweep (`v2_stage0_calibration`, `v2_pilot_traps_and_retarget`, `v2_64k`; 2,445 evals, \$35.96)
- **Protocol:** Standardized `max_tokens = 65,536`, model-aware OpenRouter reasoning config (`effort="high"` for `gpt-oss`, uncapped `enabled=True` for Qwen/DeepSeek), `512`-token no-reasoning forced-answer fallback on rare length cutoffs, clean `No-Tool` vs. `Unlimited-Tool` (no arbitrary 12-call cap), universal greedy-match diagnostics on every eval, and All-Tasks reporting with zero post-hoc exclusions.
- **Key Verified Findings (`results/v2_64k/v2_analysis_summary.json`):**
  1. **Cross-Model Power-Law Scaling (`Stage 1`, 15 cells, `C ∈ {56, 210, 2,002, 8,008}`, `steps ∈ {1, 2, 4, 6}`):**
     - `qwen4-35b-a3b` (`n=111`, `R²=0.769`): `b_C = +0.090` (`2× C → 1.06×`), `b_ops = +1.147` (`2× depth → 2.21×`).
     - `deepseek-v4.1-flash` (`n=104`, `R²=0.789`): `b_C = +0.148` (`1.11×`), `b_ops = +0.832` (`1.78×`).
     - `qwen3.8-flash` (`n=102`, `R²=0.685`): `b_C = +0.115` (`1.08×`), `b_ops = +0.863` (`1.82×`).
     - `gpt-oss-120b (high)` (`n=116`, `R²=0.707`): `b_C = −0.031` (`0.98×`), `b_ops = +0.731` (`1.66×`).
     - `gpt-oss-20b (high)` (`n=102`, `R²=0.052`, `25.6%` exact): `b_C = −0.066`, `b_ops = +0.133`.
     - All 4 strong models solved **32/32 (100.0%)** at `C = 8,008, steps = 1` with 0% caps.
  2. **Standard Random `No-Tool` vs. `Unlimited-Tool` (`Stage 2`, `N = 237` pairs, `C ∈ {2,002, 8,008}`, `s = 2`):**
     - Pooled No-Tool beat Unlimited-Tool **`80.6% vs. 71.3%`** (`47 vs. 25`, exact McNemar **`p = 0.0128`**), with `No-Tool >= Unlimited-Tool` on all 4 models (`qwen4`: `84.7% → 61.0%`, `p = 0.0066`; at `C = 8,008`: `89.7% → 55.2%`, `p = 0.0063`).
  3. **Trap 1 Isolated Peak (`Stage 3`, `N = 236` pairs, `C = 2,002`, `s ∈ {2, 4}`) & Trap 2 Negative Control:**
     - Pooled dead tie (`66.5% vs. 66.1%`, `p = 1.000`) masking a sharp capability crossover: `qwen4` harmed (`81.7% → 61.7%`, `p = 0.0169`) vs. `gpt-oss-120b` rescued (`38.3% → 60.0%`, `p = 0.0146`; `s = 4`: `16.7% → 43.3%`, `p = 0.0386`). `qwen3.8` cut 64k caps `29 → 2` and halved tokens (`65.5k → 24.1k`).
     - Verbatim trace audit decomposed Unlimited-Tool spend into: (a) **Turn-1 zero-call paralysis** (`18.5%` on `qwen4`, `24.0%` on `deepseek`, hitting 64k without calling the tool once), (b) **redundant mental simulation between calls**, and (c) **active early stopping** on 99.6th–99.95th percentile local optima.
     - Trap 2 (flat `x = 1` plateau unlock, Stage 0.5 pilot): `92%–96%` both arms across all 3 tested models (negative control).
  4. **Universal & Unfiltered Greedy Diagnostics (`Stage 4`, `N = 80`/model + `Stage 1`):**
     - All 4 strong models scored `85%–100%` across `num_greedy_overrides ∈ {0, 1, 2, 3+}` with `0.0%` exact greedy matches on all 73 combined errors; weak `gpt-oss-20b` fell monotonically in percentile (`0.81 → 0.64`) and leaned closer to greedy on `38.5%` of its 161 errors.

---

### Phase 3 — Active v3 Study: Full Binary `2^n` Formulation + Explicit-Budget Tool Economics *(Completed Dec 16, 2026; 1,052 evals, \$7.23)*
- **Why we pivoted from `C(n, k)` to full binary `2^n`:**
  1. Selecting any subset `S ⊆ {f1..fn}` (`2^n` configurations) with `score(S) = x - len(S)` removes the arbitrary cardinality knob `k`, yielding an unambiguously NP-hard problem with two clean orthogonal knobs (`2^n` and `steps_per_func` `s`).
  2. Symmetric worked-example / example-tool-call prompting eliminates Turn-1 tool inertia; Block 1 directly measures single-subset manual evaluation cost (`~224` tokens per statement per function, `80/80 = 100%` right); Protocol B charges tool output tokens against a shared cumulative budget `B` with explicit `2^n > M` impossibility math.
  3. Paper prose moved to an approval-gated `paper/content.yaml` + `paper/outline.yaml` + `paperkit` workflow (all `0/51` pieces initially `approved: false`, rendered red).
- **Key Verified Findings (`results/v3_binary_v41_flash/v3_analysis_summary.json`, `DeepInfra fp8` pinned `960/960`, 0 errors, \$5.77):**
  - **Orthogonal scaling (`Block 2`, `192/200 = 96.0%` optimal, `197/200` uncapped):** `b_s = +0.977` (`1.97×` per `2×` depth) vs. `b_C = +0.181` (`1.13×` per `2×` `2^n`), `5.4×` ratio, `R² = 0.794`, `p = 0.0002`; polynomial `tokens ∝ n^1.28 · s^0.98` (`R² = 0.797`), `~3.4n` equivalent manual evals, `151×` faster than random-order search at `2^14 = 16,384`.
  - **U-shaped Mid-Price Tool Trap (`Block 3`, `n = 12, s = 4, B = 12,000`, `40` pairs × `4` arms):** `No-Tool 30.0%` · `Terse (~103 tok/call) 27.5%` · **`Medium (~450 tok/call) 10.0%` (`p = 0.0386`, Wilcoxon `p = 0.0017`, `0/24` active)** · `Verbose (~913 tok/call) 22.5%` (`Wilcoxon p = 0.0274` vs. Medium, `0/9` active, `9/31` declined); call demand decays `72.4 → 12.8 → 1.9`.
  - **Tool-Schema Chat-Template Shift (`Block 3`, `s = 2, B = 8,000`, `80` pairs):** Passing `tools=[...]` shifts `deepseek-v4.1-flash` from telegraphic to full-sentence reasoning (`51.2% → 66.2%/67.5%/68.8%`, `p = 0.0094` at `91%` zero-call).
  - **Feasibility (`Block 4`) & Greedy (`Block 5`):** `30/30 (100%)` with Terse Tool at feasible `n = 7`; `79/80 (98.8%)` optimal on unfiltered `n = 10, s = 2` with `0.0%` greedy error matches.
  - See [`PROJECT_STATE.md`](./PROJECT_STATE.md) for the complete consolidated synthesis and cost estimates for next experiments.

### Phase 4: Draft-2 follow-ups (`v3_followups/`; Dec 16, 2026; 2,445 evals, \$16.15)
- **Why:** the 2026-12-16 review found draft 1's main claims fragile:
  - the "U-shaped" tool trap rested on p = 0.039 uncorrected;
  - power law and exponential growth in n could not be told apart over n = 7–14;
  - the tool price was reported as API deltas rather than tokens charged to the budget.
- **Pre-registration:** `paper/PREREG_v3_followups.md`, tag `prereg-v3-followups-2026-12-16`. It was committed before the replication and large-n runs started. Amendment 1 added the uncharged-filler arm after the replication had started, before any results were read.
- **Tool-price replication** (120 new instances × 9 arms, n = 12, s = 4, B = 12k, $6.44 + $1.03 amendment):
  - H1 confirmed: no tool 44.2% → 28.3% at 360 charged tokens per call (p = 0.005).
  - H2 not confirmed: 1,000 vs 360 gave 35.0% vs 28.3% (p = 0.26), so the curve is not called U-shaped.
  - Budget starvation hurts on its own: B = 5k gave 11.7%.
  - The dummy tool, the useful trace and the near-free tool were inconclusive after Holm correction.
  - The no-tool and tool prompts differ (hand example and hand cost vs tool example and cost per call).
- **Large n** (65 instances, n = 16/20/24 at s = 1 and 16/18 at s = 2, $0.70):
  - All 65 solved and none capped.
  - The power law wins on out-of-sample MSE (0.117 vs 0.150 for the exponential, 0.226 for code length), but not decisively. The exponential is closer in 3 of 5 cells and wins without n = 24.
- **Cross-model** (exploratory; same 100 grid instances per model):
  - qwen3.8-flash tracks code length like deepseek (slope 1.09).
  - qwen4-35b-a3b grows faster (slope 1.55) and hit the 64k cap 22 times.
  - gpt-oss-120b grows slower (slope 0.73), finishes in 4.6 read-throughs and solves least (64/100).
- **Confound caught:** the 512-token forced-answer turn runs with reasoning disabled.
  - On gpt-oss-120b the turn often returns an empty answer after all 512 tokens. Either the model reasons anyway, or the request is dropped by the runner's silent retry without the field on HTTP 400; the records can't tell which.
  - qwen3.8-flash re-derives in visible text and runs out of tokens.
  - Protocol B slices for these two models therefore partly measure whether an answer comes out at all. DeepSeek and qwen4 had zero parse failures.
- **Analysis reversals:**
  - The pooled fit showing no jointness effect was confounded across s. Within cells the coefficient is 0.72 [0.32, 1.10].
  - Read-throughs are not flat in n. They roughly double from n = 7 to n = 20–24 at s = 1.
- **Process notes:**
  - A hostile audit agent recomputed every number from the raw JSONL. All matched, and it found 13 framing overclaims, which were fixed.
  - `a && b && nohup c &` backgrounds the whole chain. It twice caused a duplicate run writing to the same JSONL. The loader dedups by id, so the only cost was a little spend.
