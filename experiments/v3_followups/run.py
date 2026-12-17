"""
Run one suite (from build_suites.py) on one model through the resume-safe ParallelRunner.

Example:
  python3 -m experiments.v3_followups.run --suite results/v3_followups/suites/trap.json \
      --model deepseek/deepseek-v4.1-flash --provider DeepInfra \
      --out results/v3_followups/deepseek_v41_flash/trap.jsonl --max-usd 9
Rerunning the same command resumes: finished ids are skipped, and ids whose last record
carries an API error are retried.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jstr.runner.parallel import ParallelJob, ParallelRunner

PROVIDERS = {
    # name -> OpenRouter provider preferences (fixed provider set, no silent fallback)
    "DeepInfra": {"order": ["DeepInfra"], "allow_fallbacks": False},
    "qwen4_fp8": {"order": ["AkashML", "Modal", "Morph"], "allow_fallbacks": False},
    "gptoss_bf16": {"order": ["DeepInfra", "Crusoe"], "allow_fallbacks": False},
    "Alibaba": {"order": ["Alibaba"], "allow_fallbacks": False},
}


def _drop_errored(out: Path) -> int:
    """Remove error records so their ids are retried (keeps every successful record)."""
    if not out.exists():
        return 0
    keep, dropped = [], 0
    for line in out.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("error"):
            dropped += 1
        else:
            keep.append(line)
    if dropped:
        out.with_suffix(".errors.jsonl").open("a").write(
            "\n".join(l for l in out.read_text().splitlines() if json.loads(l).get("error")) + "\n"
        )
        out.write_text("\n".join(keep) + ("\n" if keep else ""))
    return dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only", help="comma-separated id substrings to restrict to")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    records = json.loads(Path(args.suite).read_text())
    if args.only:
        keys = args.only.split(",")
        records = [r for r in records if any(k in r["id"] for k in keys)]
    if args.limit:
        records = records[: args.limit]
    out = Path(args.out)
    print(f"retrying {_drop_errored(out)} errored records")

    jobs = [
        ParallelJob(
            job_id=r["id"],
            kind="eval",
            output_path=out,
            model=args.model,
            record=r,
            provider_prefs=PROVIDERS[args.provider],
        )
        for r in records
    ]
    runner = ParallelRunner(max_budget_usd=args.max_usd, max_workers=args.workers)
    summary = runner.run_jobs(jobs, progress_every=20)
    summary.update({"suite": args.suite, "model": args.model, "provider": args.provider, "n_jobs": len(jobs)})
    print(json.dumps(summary, indent=1))
    with open(out.with_suffix(".runs.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
