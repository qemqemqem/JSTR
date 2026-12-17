"""
Build the record suites for the December 2026 v3 follow-up experiments.

  largen   Large-n scaling test (Protocol A, unconstrained): s=1 at n in {16, 20, 24} (15 each)
           and s=2 at n in {16, 18} (10 each). Heavy at n=24 (2^24 subsets per attempt): run on compy.
  calib    Single-subset calibration (Block 1 design): n in {8, 12} x s in {1, 2, 4, 6}, 5 each.
  trap     Pre-registered tool-price replication (paper/PREREG_tool_price_replication.md):
           120 fresh n=12, s=4 tasks x 9 arms, B = 12,000.
  xgrid    Cross-model grid: the first 5 Block 2 instances per (n, s) cell, prompts unchanged.
  xtrap    Cross-model tool-price slice for one model, with budget and prices scaled to that
           model's own calibration (see the pre-registration).

Every suite is a JSON list of records written under results/v3_followups/suites/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from jstr.tasks.python_binary import PythonBinaryTask

OUT = Path("results/v3_followups/suites")
TRAP_N, TRAP_S, TRAP_B, TRAP_B_STARVED = 12, 4, 12_000, 5_000
TRAP_MANUAL_EVAL_TOKENS = 894  # deepseek-v4.1-flash Block 1 median at s = 4 (draft 1)
TRAP_ARMS: Dict[str, Dict[str, Any]] = {
    "notool": dict(tool_offload=False, total_token_budget=TRAP_B),
    "notool_B5000": dict(tool_offload=False, total_token_budget=TRAP_B_STARVED),
    "dummy_tool": dict(tool_offload=True, tool_verbosity="disabled", total_token_budget=TRAP_B),
    "tool_terse": dict(tool_offload=True, tool_verbosity="terse", total_token_budget=TRAP_B),
    "tool_junk180": dict(tool_offload=True, tool_verbosity="junk:180", total_token_budget=TRAP_B),
    "tool_junk360": dict(tool_offload=True, tool_verbosity="junk:360", total_token_budget=TRAP_B),
    "tool_junk600": dict(tool_offload=True, tool_verbosity="junk:600", total_token_budget=TRAP_B),
    "tool_junk1000": dict(tool_offload=True, tool_verbosity="junk:1000", total_token_budget=TRAP_B),
    "tool_trace360": dict(tool_offload=True, tool_verbosity="trace:360", total_token_budget=TRAP_B),
}


def _save(name: str, records: List[Dict[str, Any]]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(records))
    print(f"wrote {len(records)} records -> {path}")
    return path


def build_largen() -> None:
    plan = [(1, 16, 15), (1, 20, 15), (1, 24, 15), (2, 16, 10), (2, 18, 10)]
    records = []
    for s, n, count in plan:
        for i in range(count):
            task = PythonBinaryTask.generate(num_items=n, steps_per_func=s, seed=9_100_000 + 1000 * n + 100 * s + i)
            records.append(task.to_record(f"ln_n{n}_s{s}_{i}", slice_name="large_n", prompt_mode="unconstrained"))
            print(f"  n={n} s={s} i={i} opt={task.exact_stats.opt_indices}", flush=True)
    _save("largen", records)


def build_calib() -> None:
    records = []
    for n in (8, 12):
        for s in (1, 2, 4, 6):
            for i in range(5):
                task = PythonBinaryTask.generate(num_items=n, steps_per_func=s, seed=9_300_000 + 100 * n + 10 * s + i)
                records.append(task.to_single_eval_record(f"cal_n{n}_s{s}_{i}"))
    _save("calib", records)


def trap_tasks(count: int = 120) -> List[PythonBinaryTask]:
    return [PythonBinaryTask.generate(num_items=TRAP_N, steps_per_func=TRAP_S, seed=9_200_000 + i) for i in range(count)]


def build_trap() -> None:
    records = []
    for i, task in enumerate(trap_tasks()):
        for arm, cfg in TRAP_ARMS.items():
            rec = task.to_record(
                f"tp_n{TRAP_N}_s{TRAP_S}_{i:03d}__{arm}",
                slice_name="tool_price_replication",
                prompt_mode="budgeted",
                example_eval_tokens=TRAP_MANUAL_EVAL_TOKENS if not cfg.get("tool_offload") or cfg.get("tool_verbosity") == "disabled" else None,
                extra_meta={"arm": arm, "task_index": i},
                **cfg,
            )
            records.append(rec)
    _save("trap", records)


JUNK_CTX_TOKENS = 7_700  # draft-1 Medium tool-callers carried ~7.7k tokens of padding


def build_trap_amendment() -> None:
    """Amendment 1 (exploratory, added after the pre-registration): No-Tool at the full budget with
    ~7.7k tokens of the same uninformative padding placed in the prompt and NOT charged to the
    budget. With `notool_B5000` (budget cut, no padding) it separates harm from a long padded
    context from harm from a smaller thinking budget."""
    from jstr.tasks.python_binary import format_tool_response, estimate_text_tokens

    block = json.dumps({k: v for k, v in format_tool_response(["f1"], 0, "junk:360").items() if k not in ("score", "subset_received")})
    copies = max(1, round(JUNK_CTX_TOKENS / estimate_text_tokens(block)))
    padding = "\n".join(block for _ in range(copies))
    records = []
    for i, task in enumerate(trap_tasks()):
        rec = task.to_record(
            f"tp_n{TRAP_N}_s{TRAP_S}_{i:03d}__notool_junkctx",
            slice_name="tool_price_replication",
            prompt_mode="budgeted",
            tool_offload=False,
            total_token_budget=TRAP_B,
            example_eval_tokens=TRAP_MANUAL_EVAL_TOKENS,
            extra_meta={"arm": "notool_junkctx", "task_index": i, "context_padding_tokens": estimate_text_tokens(padding)},
        )
        marker = "\nFind the subset `S`"
        assert rec["question"].count(marker) == 1
        rec["question"] = rec["question"].replace(marker, "\n**Oracle audit log:**\n```json\n" + padding + "\n```\n" + marker)
        records.append(rec)
    _save("trap_amendment_junkctx", records)


def build_xgrid() -> None:
    suite = json.loads(Path("results/v3_binary_v41_flash/suite_blocks2_5.json").read_text())
    picked, per_cell = [], {}
    for rec in suite["block2_unconstrained_grid"]:
        g = rec["scoring_guide"]
        key = (g["num_items"], g["steps_per_func"])
        if per_cell.get(key, 0) < 5:
            per_cell[key] = per_cell.get(key, 0) + 1
            picked.append(rec)
    _save("xgrid", picked)


def build_xtrap(label: str, budget: int, manual_eval_tokens: int, count: int = 60) -> None:
    """Budget and prices scaled to one model (rule in paper/PREREG_v3_followups.md, Experiment 3).
    `manual_eval_tokens` is c_m = 894 x (model's calib median at s=4) / (deepseek's on the same tasks);
    mid price = 0.405 c_m and high price = 1.10 c_m (deepseek: 362 / 986 against 894); the caller
    passes the scaled budget B_m."""
    mid = int(round(0.405 * manual_eval_tokens))
    high = int(round(1.10 * manual_eval_tokens))
    arms = {
        "notool": dict(tool_offload=False),
        "tool_terse": dict(tool_offload=True, tool_verbosity="terse"),
        "tool_mid": dict(tool_offload=True, tool_verbosity=f"junk:{mid}"),
        "tool_high": dict(tool_offload=True, tool_verbosity=f"junk:{high}"),
    }
    records = []
    for i, task in enumerate(trap_tasks(count)):
        for arm, cfg in arms.items():
            records.append(
                task.to_record(
                    f"xt_{label}_{i:03d}__{arm}",
                    slice_name="xmodel_tool_price",
                    prompt_mode="budgeted",
                    total_token_budget=budget,
                    example_eval_tokens=manual_eval_tokens if not cfg["tool_offload"] else None,
                    extra_meta={"arm": arm, "task_index": i, "price_mid": mid, "price_high": high},
                    **cfg,
                )
            )
    _save(f"xtrap_{label}", records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["largen", "calib", "trap", "trap_amendment", "xgrid", "xtrap"])
    ap.add_argument("--label")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--manual-eval-tokens", type=int)
    args = ap.parse_args()
    if args.which == "xtrap":
        build_xtrap(args.label, args.budget, args.manual_eval_tokens)
    else:
        {"largen": build_largen, "calib": build_calib, "trap": build_trap, "trap_amendment": build_trap_amendment, "xgrid": build_xgrid}[args.which]()


if __name__ == "__main__":
    main()
