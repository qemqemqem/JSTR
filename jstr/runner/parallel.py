"""
High-concurrency, connection-pooled parallel execution engine for OpenRouter evaluations.

Key design goals:
  1. Reuse keep-alive HTTPS connections via thread-local `requests.Session` pools
     (`HTTPAdapter` sized to `max_workers`), avoiding repeated TLS handshakes.
  2. Execute independent tasks, experimental blocks, and models concurrently inside
     one shared worker pool (24-32 workers typical) with adaptive 429 rate-limit backoff.
  3. Stream dependent jobs (e.g. own-trace `silent_prefix` probes) into the pool the
     instant each base trace finishes—eliminating sequential block-barrier waits.
  4. Enforce one thread-safe global `BudgetTracker`, per-file atomic JSONL append locks,
     and automatic resume-safety across crashes or restarts.
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests
from requests.adapters import HTTPAdapter

from jstr.runner.openrouter import (
    BudgetTracker,
    DEFAULT_FORCED_FALLBACK_TOKENS,
    STANDARD_REASONING_MAX_TOKENS,
    call_openrouter_chat,
    evaluate_informed_budget,
    evaluate_prefix_truncation,
    evaluate_single_record,
    get_openrouter_api_key,
)


class AdaptiveRateLimiter:
    """
    Lightweight thread-safe rate-limit coordinator.
    Zero overhead during normal operation; if any worker encounters HTTP 429,
    all workers briefly yield until the shared cooldown window expires.
    """

    def __init__(self, initial_backoff_s: float = 1.0, max_backoff_s: float = 20.0):
        self._lock = threading.Lock()
        self._pause_until = 0.0
        self._current_backoff = initial_backoff_s
        self._initial_backoff = initial_backoff_s
        self._max_backoff = max_backoff_s
        self.rate_limit_events = 0

    def wait_if_paused(self) -> None:
        while True:
            with self._lock:
                remaining = self._pause_until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.5))

    def notify_rate_limited(self) -> float:
        with self._lock:
            self.rate_limit_events += 1
            delay = self._current_backoff
            self._pause_until = max(self._pause_until, time.monotonic() + delay)
            self._current_backoff = min(self._max_backoff, self._current_backoff * 1.75)
            return delay

    def notify_success(self) -> None:
        with self._lock:
            if self._current_backoff > self._initial_backoff:
                self._current_backoff = max(self._initial_backoff, self._current_backoff * 0.85)


class SessionPool:
    """Thread-local keep-alive `requests.Session` pool sized for high concurrency."""

    def __init__(self, pool_size: int = 32):
        self._pool_size = max(4, int(pool_size))
        self._local = threading.local()
        self._lock = threading.Lock()
        self._sessions: List[requests.Session] = []

    def get(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=self._pool_size,
                pool_maxsize=self._pool_size,
                max_retries=0,
            )
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._local.session = sess
            with self._lock:
                self._sessions.append(sess)
        return sess

    def close_all(self) -> None:
        with self._lock:
            for sess in self._sessions:
                try:
                    sess.close()
                except Exception:
                    pass
            self._sessions.clear()


@dataclass
class ParallelJob:
    """
    A single unit of evaluation work submitted to `ParallelRunner`.

    Supported `kind` values:
      - `"eval"`: standard evaluation via `evaluate_single_record`
      - `"silent_prefix"`: own-trace prefix truncation via `evaluate_prefix_truncation`
      - `"informed_budget"`: budget-warned evaluation via `evaluate_informed_budget`
    """

    job_id: str
    kind: str
    output_path: Path
    model: str
    record: Dict[str, Any]
    regime: str = "reasoning"
    reasoning_budget: Optional[int] = None
    reasoning_effort: Optional[str] = None
    max_tokens: int = STANDARD_REASONING_MAX_TOKENS
    max_tool_turns: int = 10
    forced_fallback_tokens: int = DEFAULT_FORCED_FALLBACK_TOKENS
    provider_prefs: Optional[Dict[str, Any]] = None
    target_tokens: Optional[int] = None
    base_result: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def _load_completed_records(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load non-error completed records from an existing JSONL file for resume-safety."""
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row.get("error") and "id" in row:
            done[str(row["id"])] = row
    return done


class ParallelRunner:
    """
    Concurrent multi-job, multi-file, resume-safe OpenRouter evaluation runner.

    Supports both flat batches (`run_jobs`) and streaming DAG execution (`run_study_dag`)
    where dependent follow-up jobs (such as `silent_prefix` probes) launch immediately
    as each parent job completes.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_budget_usd: float = 10.0,
        max_workers: int = 24,
        chat_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        env_path: Path = Path(".env"),
    ):
        self.api_key = api_key if api_key is not None else get_openrouter_api_key(env_path)
        self.max_workers = max(1, int(max_workers))
        self.budget_tracker = BudgetTracker(max_budget_usd=max_budget_usd)
        self.rate_limiter = AdaptiveRateLimiter()
        self.session_pool = SessionPool(pool_size=self.max_workers + 4)
        self._custom_chat_fn = chat_fn
        self._file_locks_guard = threading.Lock()
        self._file_locks: Dict[Path, threading.Lock] = {}

    def _get_file_lock(self, path: Path) -> threading.Lock:
        resolved = path.resolve()
        with self._file_locks_guard:
            lock = self._file_locks.get(resolved)
            if lock is None:
                lock = threading.Lock()
                self._file_locks[resolved] = lock
            return lock

    def _pooled_chat(self, **kwargs: Any) -> Dict[str, Any]:
        """Wrapper injecting thread-local keep-alive session + adaptive 429 backoff."""
        self.rate_limiter.wait_if_paused()
        if self._custom_chat_fn is not None:
            try:
                res = self._custom_chat_fn(**kwargs)
                self.rate_limiter.notify_success()
                return res
            except Exception as exc:
                if "429" in str(exc):
                    self.rate_limiter.notify_rate_limited()
                raise

        kwargs = dict(kwargs)
        kwargs.setdefault("session", self.session_pool.get())
        try:
            res = call_openrouter_chat(**kwargs)
            self.rate_limiter.notify_success()
            return res
        except Exception as exc:
            if "429" in str(exc):
                self.rate_limiter.notify_rate_limited()
            raise

    def _execute_one(self, job: ParallelJob) -> Optional[Dict[str, Any]]:
        if not self.budget_tracker.can_spend():
            return None
        if job.kind == "eval":
            return evaluate_single_record(
                record=job.record,
                model=job.model,
                api_key=self.api_key,
                budget_tracker=self.budget_tracker,
                regime=job.regime,
                reasoning_budget=job.reasoning_budget,
                reasoning_effort=job.reasoning_effort,
                max_tokens=job.max_tokens,
                max_tool_turns=job.max_tool_turns,
                forced_fallback_tokens=job.forced_fallback_tokens,
                provider_prefs=job.provider_prefs,
                chat_fn=self._pooled_chat,
            )
        if job.kind == "silent_prefix":
            if job.base_result is None or job.target_tokens is None:
                raise ValueError("silent_prefix job requires base_result and target_tokens")
            return evaluate_prefix_truncation(
                record=job.record,
                base_result=job.base_result,
                target_tokens=int(job.target_tokens),
                model=job.model,
                api_key=self.api_key,
                budget_tracker=self.budget_tracker,
                chat_fn=self._pooled_chat,
            )
        if job.kind == "informed_budget":
            if job.target_tokens is None:
                raise ValueError("informed_budget job requires target_tokens")
            return evaluate_informed_budget(
                record=job.record,
                target_tokens=int(job.target_tokens),
                model=job.model,
                api_key=self.api_key,
                budget_tracker=self.budget_tracker,
                chat_fn=self._pooled_chat,
            )
        raise ValueError(f"Unknown ParallelJob kind: {job.kind}")

    def _append_result(self, output_path: Path, result: Dict[str, Any]) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lock = self._get_file_lock(output_path)
        line = json.dumps(result) + "\n"
        with lock:
            with open(output_path, "a") as fout:
                fout.write(line)
                fout.flush()

    def run_jobs(
        self,
        jobs: Sequence[ParallelJob],
        on_complete: Optional[Callable[[ParallelJob, Dict[str, Any]], Sequence[ParallelJob]]] = None,
        progress_every: int = 25,
    ) -> Dict[str, Any]:
        """
        Execute `jobs` concurrently with resume-safety and optional dynamic DAG spawning.

        If `on_complete(job, result)` is supplied, any child `ParallelJob`s it returns are
        immediately queued into the active pool (unless already completed on disk).
        """
        t0 = time.monotonic()

        # Pre-load completed IDs per output path for resume-safety
        done_by_path: Dict[Path, Dict[str, Dict[str, Any]]] = {}
        seen_paths: Set[Path] = set()

        def ensure_loaded(path: Path) -> Dict[str, Dict[str, Any]]:
            rp = path.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                done_by_path[rp] = _load_completed_records(rp)
            return done_by_path[rp]

        skipped = 0
        completed = 0
        errors = 0
        pending_initial: List[ParallelJob] = []
        resumed_callbacks: List[Tuple[ParallelJob, Dict[str, Any]]] = []

        for job in jobs:
            done_map = ensure_loaded(job.output_path)
            if job.job_id in done_map:
                skipped += 1
                if on_complete is not None:
                    resumed_callbacks.append((job, done_map[job.job_id]))
            else:
                pending_initial.append(job)

        # Spawn any child jobs from already-resumed parent records
        for parent_job, parent_res in resumed_callbacks:
            assert on_complete is not None
            for child in on_complete(parent_job, parent_res):
                child_done = ensure_loaded(child.output_path)
                if child.job_id in child_done:
                    skipped += 1
                else:
                    pending_initial.append(child)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                in_flight: Dict[concurrent.futures.Future, ParallelJob] = {}
                for job in pending_initial:
                    fut = pool.submit(self._execute_one, job)
                    in_flight[fut] = job

                while in_flight:
                    done_futs, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_futs:
                        job = in_flight.pop(fut)
                        res = fut.result()
                        if res is None:
                            continue
                        self._append_result(job.output_path, res)
                        completed += 1
                        if res.get("error"):
                            errors += 1
                        else:
                            ensure_loaded(job.output_path)[str(res["id"])] = res
                            if on_complete is not None:
                                for child in on_complete(job, res):
                                    child_done = ensure_loaded(child.output_path)
                                    if child.job_id in child_done:
                                        skipped += 1
                                    elif self.budget_tracker.can_spend():
                                        cfut = pool.submit(self._execute_one, child)
                                        in_flight[cfut] = child
                        if progress_every > 0 and completed % progress_every == 0:
                            dt = max(0.001, time.monotonic() - t0)
                            rate = completed / (dt / 60.0)
                            print(
                                f"[parallel] done={completed} skipped={skipped} errs={errors} "
                                f"in_flight={len(in_flight)} spend=${self.budget_tracker.spent_usd:.4f} "
                                f"rate={rate:.1f}/min",
                                flush=True,
                            )
        finally:
            self.session_pool.close_all()

        elapsed = max(0.001, time.monotonic() - t0)
        return {
            "completed": completed,
            "skipped_resumed": skipped,
            "errors": errors,
            "spend_usd": round(self.budget_tracker.spent_usd, 6),
            "budget_cap_hit": self.budget_tracker.budget_exceeded,
            "rate_limit_events": self.rate_limiter.rate_limit_events,
            "elapsed_s": round(elapsed, 3),
            "evals_per_min": round(completed / (elapsed / 60.0), 2),
            "max_workers": self.max_workers,
        }


def run_study_dag(
    suite_path: str | Path,
    output_dir: str | Path,
    model: str,
    max_budget_usd: float = 10.0,
    max_workers: int = 24,
    max_tokens: int = STANDARD_REASONING_MAX_TOKENS,
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    paired_id_prefixes: Sequence[str] = ("q4_n10_k4_s2_", "q4_n12_k4_s2_", "q4_n14_k5_s2_"),
    silent_prefix_ts: Sequence[int] = (0, 500, 1000, 2000, 4000, 8000),
    informed_budget_ts: Sequence[int] = (500, 1000, 2000, 4000),
    api_key: Optional[str] = None,
    chat_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Run an entire 5-block study in ONE unified parallel worker pool:
      - Core grid, informed budgets, tool ablations, and greedy diagnostic all run
        concurrently right from t = 0.
      - Dependent `silent_prefix` probes stream into the pool the instant each paired
        base trace completes (no block-level barriers!).
    """
    suite_file = Path(suite_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(l) for l in suite_file.read_text().splitlines() if l.strip()]

    slice_to_file = {
        "core_grid": out_dir / "block1_core_grid.jsonl",
        "tool_cap12": out_dir / "block4_tool_ablation.jsonl",
        "tool_unbounded": out_dir / "block4_tool_ablation.jsonl",
        "greedy_diag": out_dir / "block5_greedy_diag.jsonl",
    }
    b2_path = out_dir / "block2_silent_prefix.jsonl"
    b3_path = out_dir / "block3_informed_budget.jsonl"

    paired_prefixes = tuple(paired_id_prefixes)
    initial_jobs: List[ParallelJob] = []

    for rec in records:
        sl = str(rec.get("slice", ""))
        out_path = slice_to_file.get(sl, out_dir / f"{sl or 'eval'}.jsonl")
        initial_jobs.append(
            ParallelJob(
                job_id=str(rec["id"]),
                kind="eval",
                output_path=out_path,
                model=model,
                record=rec,
                regime="reasoning",
                reasoning_budget=reasoning_budget,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                meta={"spawn_silent": sl == "core_grid" and str(rec["id"]).startswith(paired_prefixes)},
            )
        )
        # Informed budget runs are 100% independent of Block 1 -> launch immediately in parallel!
        if sl == "core_grid" and str(rec["id"]).startswith(paired_prefixes):
            for t_toks in informed_budget_ts:
                initial_jobs.append(
                    ParallelJob(
                        job_id=f"{rec['id']}__informed_T{t_toks}",
                        kind="informed_budget",
                        output_path=b3_path,
                        model=model,
                        record=rec,
                        target_tokens=int(t_toks),
                    )
                )

    def spawn_silent_children(job: ParallelJob, res: Dict[str, Any]) -> List[ParallelJob]:
        if not job.meta.get("spawn_silent"):
            return []
        return [
            ParallelJob(
                job_id=f"{job.record['id']}__silent_T{t_toks}",
                kind="silent_prefix",
                output_path=b2_path,
                model=model,
                record=job.record,
                target_tokens=int(t_toks),
                base_result=res,
            )
            for t_toks in silent_prefix_ts
        ]

    runner = ParallelRunner(
        api_key=api_key,
        max_budget_usd=max_budget_usd,
        max_workers=max_workers,
        chat_fn=chat_fn,
    )
    return runner.run_jobs(initial_jobs, on_complete=spawn_silent_children)
