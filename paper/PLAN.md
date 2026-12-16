# JSTR Clean v2 Experimental Protocol & Data-Collection Plan

*(Supersedes the December 10 prototype plan and archives the earlier 20k-ceiling pilot runs. Strictly Analysis Ladder Levels 1–2: empirical patterns first, mechanistic claims later.)*

---

## 1. Methodological Standards Locked for Clean v2

Following 2025–2026 reasoning-model evaluation best practices (DeepSeek-R1, Qwen3/4, AIME, EvalScope) and two critical confounds caught during pilot auditing, **all prior 20,000-token pilot runs are archived and excluded from v2 paper tables**. Every Clean v2 evaluation follows five strict rules:

1. **Standard 64k Output Ceiling (`max_tokens = 65,536`):**
   - Exact power-of-two ceiling supported natively across all 5 target models on OpenRouter (`qwen4-35b-a3b`: 65,536; `qwen3.8-flash`: 131,072; `deepseek-v4.1-flash`: 943,718; `gpt-oss-120b/20b`: 117,964).
   - **No artificial `16,000` reasoning clamp:** target `< 1–2%` natural truncation rate so we measure *reasoning capability*, not timer crashes.
2. **Model-Aware OpenRouter `reasoning` Config (`default_reasoning_params`):**
   - OpenRouter's `reasoning.effort` and `reasoning.max_tokens` are mutually exclusive.
   - OpenAI effort-based models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) use `reasoning: {"effort": "high", "exclude": false}` (Stage 0 proved that passing `max_tokens: 16000` silently left `gpt-oss-120b` in low/default effort, creating an artifactual "Effort Collapse" that vanished completely under `effort="high"`!).
   - Qwen and DeepSeek models use `reasoning: {"enabled": true, "exclude": false}` with no sub-ceiling clamp.
3. **`512`-Token Forced-Answer Fallback + Transparent Logging:**
   - If a run still hits `finish_reason == "length"` (or exhausts tokens inside `<think>` with an empty visible reply), run one `max_tokens = 512, disable_reasoning = True` follow-up call passing the model's partial trace to recover its best guess.
   - Always log `hit_token_cap`, `raw_parse_ok`, `used_forced_fallback`, and `raw_metrics` alongside final `metrics`.
4. **Clean Tool Comparison: `No-Tool` vs. `Unlimited-Tool`:**
   - Primary comparison drops arbitrary call caps (`cap12`) and compares pure static reasoning (`No-Tool`) directly against an exact unlimited black-box evaluator (`eval_candidate(S)` returning only final `x`).
5. **Universal Greedy-Choice Match Metrics on EVERY Evaluation:**
   - Computed in `score_python_subset_response` across *all* blocks (filtered, unfiltered, No-Tool, Unlimited-Tool, Trap 1, Trap 2):
     - `matches_seq_greedy`, `matches_unary_greedy`
     - `overlap_with_opt`, `overlap_with_seq_greedy`, `closer_to_greedy_than_opt`
     - `num_greedy_overrides`

---

## 2. Core Research Questions (Token-Budget Awareness Dropped)

*(Token-budget awareness is well-studied in 2025–2026 literature—e.g., Muennighoff et al. s1, Aggarwal & Welleck L1/LCPO, Han et al. TALE—so we drop budget-cutoff sweeps from v2 to focus 100% of our spend on our four novel questions.)*

1. **Q1 — Search-Space vs. Evaluation-Depth Elasticities:**
   - Fit $\log(\text{tokens}) = b_0 + b_C \log C(n, k) + b_{\text{ops}} \log(\text{mean\_executed\_ops})$.
   - Report in **concrete, unit-exact terms**: token multiplier per `2×` increase in `eval_steps_per_input` ($2^{b_{\text{ops}}}$) vs. per `2×` increase in `C(n, k)` ($2^{b_C}$), and the equivalent search-space multiple $2^{b_{\text{ops}} / b_C}$ matching a `2×` depth increase.
2. **Q2 — Clean `No-Tool` vs. `Unlimited-Tool` on Standard Random Problems:**
   - With `max_tokens = 65,536` (no 20k timer) and unlimited tool calls (no 12-call cap), does an exact black-box evaluator help, tie, or hurt across models? Measure empirical pruning fraction $\alpha = \text{calls\_used} / C(n, k)$ and token shifts directly.
3. **Q3 — Two Tool Traps (`No-Tool` vs. `Unlimited-Tool`):**
   - **Trap 1 (Filtering — Natural Isolated Global Peak, `generate_isolated_peak`):** Exact same uniform random grammar, filtered for instances with a strict 1-swap local peak in the top `>= 95th` percentile sharing `<= 1` function with `S*` (Hamming distance `>= k - 1`).
   - **Trap 2 (Constructive — Flat Plateau + Hidden State Unlock, `generate_flat_plateau_unlock`):** Deterministic 2-step Python functions where `>= 90%` (typically `96%–99.9%`) of all `C(n, k)` subsets evaluate to flat `x = 1` (zero black-box gradient), featuring one hidden `k`-function unlock chain plus one smaller reachable decoy payoff and one larger unreachable mirage payoff (blocking naive "find the largest constant" shortcuts).
4. **Q4 — Greedy-Heuristic Diagnostics (Universal + Unfiltered):**
   - Measure accuracy vs. `num_greedy_overrides` on unfiltered random problems AND greedy-choice match rate on errors across *every* experimental block.

---

## 3. Staged Data-Collection Matrix & Budget

| Stage | Design | Models | Evals | Est. Spend | Status |
|---|---|---|---:|---:|---|
| **Stage 0: Sanity & Calibration** | `gpt-oss-120b/20b` with `effort="high"` (`s ∈ {1,2,4}`); hardest `(14,5,s=4)` truncation check at `65,536` on 3 strong models | All 5 models | 24 | **~\$0.35** | **Running / Complete** |
| **Stage 1: Clean 3-Knob Scaling Grid (No-Tool)** | `4` search spaces (`C = 56, 210, 495, 2,002`) × `4` depths (`steps = 1, 2, 3, 4`) × `15` tasks/cell | `qwen4-35b-a3b`, `qwen3.8-flash`, `deepseek-v4.1-flash`, `gpt-oss-120b` (`high`), `gpt-oss-20b` (`high`) | 1,200 | **~\$6.50** | Ready (awaiting go-ahead after Stage 0 review) |
| **Stage 2: Standard `No-Tool` vs. `Unlimited-Tool`** | Paired at `C = 495` & `C = 2,002` (`steps = 2`): `150` pairs on `qwen4` + `60` pairs each on `qwen3.8`, `deepseek-v4.1`, `gpt-oss-120b` | 4 models | 660 | **~\$5.50** | Ready |
| **Stage 3: Two Tool Traps (`No-Tool` vs. `Unlimited-Tool`)** | **Trap 1 (Filtered Isolated Peak)** + **Trap 2 (Constructive Flat-Plateau Unlock)**: `100` pairs each on `qwen4` + `50` pairs each on `qwen3.8`, `deepseek-v4.1`, `gpt-oss-120b` | 4 models | 1,000 | **~\$8.00** | Ready |
| **Stage 4: Unfiltered Greedy Diagnostic** | `80` unfiltered random `(10, 4, s=2)` tasks/model (scoring `num_greedy_overrides` + universal greedy-match metrics) | All 5 models | 400 | **~\$2.00** | Ready |
| **Total Clean v2** | **Standard `max_tokens = 65,536`, `512`-tok fallback, zero 20k contamination** | **5 open-weights models** | **~3,284** | **~\$22–\$28** *(cap \$35)* | **Staged** |
