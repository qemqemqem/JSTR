"""Unit tests for the high-concurrency parallel OpenRouter runner (`jstr/runner/parallel.py`)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

from jstr.runner.parallel import (
    AdaptiveRateLimiter,
    ParallelJob,
    ParallelRunner,
    run_study_dag,
)
from jstr.tasks.python_subset import PythonSubsetTask


def _fake_chat_factory(delay_s: float = 0.03, cost: float = 0.001, fail_429_once: bool = False):
    state = {"calls": 0, "in_flight": 0, "max_in_flight": 0, "did_429": False}
    lock = threading.Lock()

    def fake_chat(**kwargs: Any) -> Dict[str, Any]:
        with lock:
            state["calls"] += 1
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
            should_429 = fail_429_once and not state["did_429"]
            if should_429:
                state["did_429"] = True
        try:
            time.sleep(delay_s)
            if should_429:
                raise RuntimeError("HTTP 429: rate limited")
            return {
                "usage": {"prompt_tokens": 80, "completion_tokens": 30, "reasoning_tokens": 20, "cost": cost},
                "choices": [{"message": {"content": "Answer: f1, f2, f3", "reasoning": "step1 step2 step3 step4"}}],
            }
        finally:
            with lock:
                state["in_flight"] -= 1

    return fake_chat, state


def test_parallel_runner_achieves_real_concurrency_and_resume_safety(tmp_path: Path):
    tasks = [PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=1, filter_greedy=False, seed=800 + i) for i in range(12)]
    out_file = tmp_path / "batch.jsonl"
    jobs = [
        ParallelJob(
            job_id=f"job_{i}",
            kind="eval",
            output_path=out_file,
            model="fake/model",
            record=t.to_record(f"job_{i}"),
        )
        for i, t in enumerate(tasks)
    ]

    chat_fn, stats = _fake_chat_factory(delay_s=0.05, cost=0.001)
    runner = ParallelRunner(api_key="fake", max_budget_usd=1.0, max_workers=6, chat_fn=chat_fn)
    summary = runner.run_jobs(jobs, progress_every=0)

    assert summary["completed"] == 12
    assert summary["errors"] == 0
    assert summary["skipped_resumed"] == 0
    # 12 jobs x 0.05s = 0.60s serial; with 6 workers should take ~0.10-0.25s and hit >=4 concurrent
    assert stats["max_in_flight"] >= 4
    assert summary["elapsed_s"] < 0.45

    lines = [json.loads(l) for l in out_file.read_text().splitlines() if l.strip()]
    assert len(lines) == 12
    assert len({r["id"] for r in lines}) == 12

    # Second run must resume cleanly with 0 new API calls!
    chat_fn2, stats2 = _fake_chat_factory(delay_s=0.01)
    runner2 = ParallelRunner(api_key="fake", max_budget_usd=1.0, max_workers=6, chat_fn=chat_fn2)
    summary2 = runner2.run_jobs(jobs, progress_every=0)
    assert summary2["completed"] == 0
    assert summary2["skipped_resumed"] == 12
    assert stats2["calls"] == 0


def test_parallel_runner_enforces_global_budget_cap(tmp_path: Path):
    tasks = [PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=1, filter_greedy=False, seed=850 + i) for i in range(10)]
    out_file = tmp_path / "budget.jsonl"
    jobs = [
        ParallelJob(job_id=f"b_{i}", kind="eval", output_path=out_file, model="fake/m", record=t.to_record(f"b_{i}"))
        for i, t in enumerate(tasks)
    ]
    # Serial workers=1 so cap stops cleanly at 3 x $0.01 = $0.03
    chat_fn, _ = _fake_chat_factory(delay_s=0.005, cost=0.01)
    runner = ParallelRunner(api_key="fake", max_budget_usd=0.025, max_workers=1, chat_fn=chat_fn)
    summary = runner.run_jobs(jobs, progress_every=0)
    assert summary["budget_cap_hit"] is True
    assert summary["completed"] == 3


def test_study_dag_streams_dependent_silent_prefix_jobs(tmp_path: Path):
    suite_path = tmp_path / "suite.jsonl"
    recs = []
    for i in range(2):
        t = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=1, filter_greedy=False, seed=900 + i)
        rid = f"q4_n10_k4_s2_{i}"
        recs.append(t.to_record(rid, slice_name="core_grid", tool_offload=False))
        recs.append(t.to_record(f"{rid}_tool_cap12", slice_name="tool_cap12", tool_offload=True, tool_call_budget=12))
    suite_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    chat_fn, _ = _fake_chat_factory(delay_s=0.01, cost=0.001)
    out_dir = tmp_path / "out"
    summary = run_study_dag(
        suite_path=suite_path,
        output_dir=out_dir,
        model="fake/model",
        max_budget_usd=1.0,
        max_workers=8,
        paired_id_prefixes=("q4_n10_k4_s2_",),
        silent_prefix_ts=(0, 500),
        informed_budget_ts=(500,),
        api_key="fake",
        chat_fn=chat_fn,
    )
    assert summary["errors"] == 0
    # 2 core_grid + 2 tool_cap12 + 2 informed (T=500) + 4 silent (2 x {0, 500}) = 10 jobs!
    assert summary["completed"] == 10
    assert len((out_dir / "block1_core_grid.jsonl").read_text().splitlines()) == 2
    assert len((out_dir / "block2_silent_prefix.jsonl").read_text().splitlines()) == 4
    assert len((out_dir / "block3_informed_budget.jsonl").read_text().splitlines()) == 2
    assert len((out_dir / "block4_tool_ablation.jsonl").read_text().splitlines()) == 2


def test_adaptive_rate_limiter_triggers_backoff():
    rl = AdaptiveRateLimiter(initial_backoff_s=0.05, max_backoff_s=0.2)
    t0 = time.monotonic()
    rl.wait_if_paused()
    assert time.monotonic() - t0 < 0.02

    delay = rl.notify_rate_limited()
    assert delay == 0.05
    assert rl.rate_limit_events == 1
    t1 = time.monotonic()
    rl.wait_if_paused()
    assert time.monotonic() - t1 >= 0.04
    rl.notify_success()
