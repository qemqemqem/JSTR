# Pre-registration: v3 follow-ups (2026-12-16)

Written and committed **before** the tool-price replication and the large-n runs started. The
cross-model calibration runs (`calib`, `xgrid`) had already started when this was written; they
test no hypothesis here and their results had not been analysed. Code: `experiments/v3_followups/`
and `jstr/tasks/python_binary.py` at the commit that adds this file. Results go to
`results/v3_followups/` (gitignored, kept locally). Spend cap for all follow-ups together: $25.

## Experiment 1: tool-price replication (confirmatory)

**Why.** Draft 1 reported that a mid-priced tool lowered accuracy (No-Tool 12/40 = 30.0% vs
Medium 4/40 = 10.0%, exact McNemar p = 0.039, 10 vs 2 discordant pairs) and that accuracy
rose again for the most expensive tool (Verbose 9/40 = 22.5%; Verbose vs Medium p = 0.18).
That rests on 40 pairs, a single significant comparison, and no controls for the tool
schema itself, for budget loss, or for the content of the tool output.

**Model.** deepseek/deepseek-v4.1-flash, provider pinned to DeepInfra (fp8), no fallback,
temperature 0, reasoning on, uncapped within the budget.

**Tasks.** 120 fresh instances, n = 12 (4,096 subsets), s = 4, generator seeds
9,200,000 to 9,200,119, same generator and filters as draft 1. None overlaps draft 1's Block 3
tasks (checked). Every task runs in every arm (paired design).

**Arms.** Shared episode budget B counts thinking tokens, tool-call arguments and tool-output
tokens. "Charged price" is the tool-output size the runner deducts per call
(`estimate_text_tokens` of the response JSON); the prompt states the price per call including
call overhead and the implied maximum number of calls M.

| Arm | Tool | Charged output per call | B | Prompt |
|---|---|---|---|---|
| `notool` | none | — | 12,000 | No-Tool (worked example, 894 tokens per manual evaluation) |
| `notool_B5000` | none | — | 5,000 | No-Tool, budget cut to about what draft-1 Medium tool-callers had left for thinking |
| `dummy_tool` | schema attached, disabled (returns an error) | ~15 | 12,000 | identical to `notool`, word for word |
| `tool_terse` | score only | ~3 | 12,000 | Tool |
| `tool_junk180` | score + uninformative padding | 180 | 12,000 | Tool |
| `tool_junk360` | score + uninformative padding (≈ draft-1 Medium, 362) | 360 | 12,000 | Tool |
| `tool_junk600` | score + uninformative padding | 600 | 12,000 | Tool |
| `tool_junk1000` | score + uninformative padding (≈ draft-1 Verbose, 986) | 1,000 | 12,000 | Tool |
| `tool_trace360` | score + state after each selected function, padded | 360 | 12,000 | Tool |

**Primary outcome.** Optimal-subset accuracy: the submitted subset is the unique optimum.
Parse failures count as wrong. Secondary outcomes: percentile rank, tool calls per task,
thinking tokens, tool-output tokens.

**Confirmatory hypotheses** (exact two-sided McNemar on paired accuracy, α = 0.05 each):
- **H1 (replication):** `tool_junk360` accuracy is lower than `notool`.
- **H2 (rebound):** `tool_junk1000` accuracy is higher than `tool_junk360`.
- We will call the curve "U-shaped" only if both H1 and H2 hold (an intersection-union test,
  so no correction is needed). If H1 fails we report that the draft-1 effect did not replicate.

**Secondary tests** (exact McNemar, Holm-corrected across these four):
- S1 schema effect: `dummy_tool` vs `notool`.
- S2 information at matched price: `tool_trace360` vs `tool_junk360`.
- S3 manipulation check: `notool_B5000` vs `notool` (a smaller budget should lower accuracy).
- S4 cheap tool: `tool_terse` vs `notool`.
Wilcoxon signed-rank tests on percentile rank are reported alongside, as secondary.

**Descriptive only (no causal claims):** accuracy and calls against charged price with Wilson
95% intervals; accuracy split by whether a run called the tool (this conditions on the model's
own choice); budget composition per arm.

**Power.** Simulated with exact McNemar at N = 120: 0.99 if the true rates are 30% vs 10%,
0.84 for 30% vs 15%, 0.62 for 30% vs 18%; 0.78 for the rebound if the rates are 22.5% vs 10%.

**My predictions (written down, not tested):** `notool` ≈ 30%; `tool_junk360` ≈ 15–20%
(smaller than draft 1, which was a small-sample estimate); `tool_junk1000` ≈ 25%;
`dummy_tool` ≈ `notool`; `tool_trace360` > `tool_junk360`; `notool_B5000` ≈ 10%.

**Data handling.** All 1,080 evaluations run. API errors are retried until a valid record exists;
no other exclusions, no early stopping, no re-runs of valid records.

## Experiment 2: large-n scaling (confirmatory)

**Why.** Over n = 7–14 a power law in n (`tokens ∝ n^1.28 s^0.98`, R² = 0.797) and an
exponential with a small base (`tokens ∝ 1.13^n s^0.98`, R² = 0.794) fit equally well, so
draft 1 cannot say "polynomial, not exponential". The fits disagree at larger n.

**Design.** Same model and provider, Protocol A (no budget, no tool, max_tokens = 65,536).
s = 1 at n = 16, 20, 24 (15 instances each); s = 2 at n = 16, 18 (10 each). Seeds
9,100,000 + 1000n + 100s + i. Ground truth by exact enumeration of all 2^n subsets.

**Models compared**, each fitted on draft 1's 197 uncapped Block 2 runs (log natural):
- (P) power: log tokens = 5.9559 + 1.2768 log n + 0.9772 log s
- (E) exponential: log tokens = 7.5989 + 0.1256 n + 0.9771 log s
- (L) code length: log tokens = 5.5995 + 1.0210 log(lines of code in f1..fn)

Predicted median thinking tokens:

| cell | (P) power | (E) exponential |
|---|---|---|
| s=1, n=16 | 13,307 | 14,899 |
| s=1, n=20 | 17,693 | 24,626 |
| s=1, n=24 | 22,331 | 40,703 |
| s=2, n=16 | 26,197 | 29,329 |
| s=2, n=18 | 30,448 | 37,706 |

**Decision rule.** On the new uncapped runs, the model with the lower mean squared error in
log tokens is preferred; we also report the refitted exponent on n at s = 1 using n = 7–24.
Runs that hit the 65,536 ceiling are reported per cell and treated as "at least 65,536"; a cap
rate above 20% in a cell counts as evidence for faster-than-predicted growth in that cell.
Accuracy per cell is reported.

## Experiment 3: cross-model checks (exploratory)

Models and pinned providers: qwen/qwen4-35b-a3b (fp8: AkashML, Modal, Morph),
openai/gpt-oss-120b (reasoning effort high; bf16: DeepInfra, Crusoe), qwen/qwen3.8-flash
(Alibaba). deepseek-v4.1-flash also runs the calibration set.
- `calib`: 40 fresh single-subset evaluations (n ∈ {8, 12} × s ∈ {1, 2, 4, 6}, 5 each).
- `xgrid`: the first 5 draft-1 Block 2 instances per (n, s) cell (100 problems), prompts unchanged.
- `xtrap`: 60 tasks (the first 60 Experiment 1 tasks) × 4 arms (`notool`, `tool_terse`,
  `tool_mid`, `tool_high`). Budget and prices are scaled to each model so the economics match
  deepseek's:
  - manual cost c_m = 894 × (model's median calib tokens at s = 4) / (deepseek's median on the same calib tasks);
  - mid price = 0.405 c_m and high price = 1.10 c_m (deepseek: 362 and 986 against 894);
  - B_m = 12,000 × F_m / F_ds, where F is the power-law fit (log tokens on log n and log s, uncapped runs) of the model's `xgrid` runs evaluated at n = 12, s = 4, and F_ds is the same fit on deepseek's draft-1 runs of the same 100 instances.
Reported with confidence intervals and labelled exploratory: the code-length law per model, and
`tool_mid` vs `notool` per model.

## Amendment 1 (2026-12-16, after the Experiment 1 run had started, before any results were read)

Added one **exploratory** arm, `notool_junkctx`: the `notool` prompt at B = 12,000 with ~7,700
tokens of the same uninformative padding (21 copies of a padded tool-response envelope without
score or subset) placed before the final instruction, **not** charged to the budget.
Reason: the related-work review found that input length alone can lower accuracy even when the
padding is uninformative (Du et al., Findings of EMNLP 2025; Levy et al., ACL 2024), so
`notool_B5000` alone cannot separate a smaller thinking budget from a long padded context.
Comparison reported (not part of the confirmatory tests or the Holm family):
`notool_junkctx` vs `notool`, exact McNemar, labelled exploratory. Suite:
`results/v3_followups/suites/trap_amendment_junkctx.json` (same 120 tasks).
