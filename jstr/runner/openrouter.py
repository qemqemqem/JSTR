"""
Concurrent OpenRouter evaluation runner with:
- Exact real-time USD spend tracking & hard budget ceiling (safe below $30)
- Controllable reasoning / thinking token budgets & raw <think> trace capture
- Multi-turn Tool-Offload (eval_candidate, c -> 1) support for Hypothesis H6
- Resume-safe incremental JSONL output logging
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from jstr.analysis.trace_audit import audit_transform_trace
from jstr.tasks import TASK_SCORERS, eval_candidate_tool, eval_python_subset_tool

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

EVAL_CANDIDATE_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "eval_candidate",
            "description": "Compute the exact ground-truth score of a candidate subset of items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selected_items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of exact item names (e.g. ['f1', 'f3', 'f5'] or ['R1', 'R3', 'R5']).",
                    }
                },
                "required": ["selected_items"],
            },
        },
    }
]


def load_dotenv(env_path: Path = Path(".env")) -> Dict[str, str]:
    """Minimal zero-dependency .env loader."""
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        loaded[k] = v
        os.environ.setdefault(k, v)
    return loaded


def get_openrouter_api_key(env_path: Path = Path(".env")) -> str:
    load_dotenv(env_path)
    for var in ("OPENROUTER_API_KEY", "OPENROUTER_KEY", "OR_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    raise RuntimeError(
        "No OpenRouter API key found. Add OPENROUTER_API_KEY=... to .env or environment."
    )


class BudgetTracker:
    """Thread-safe spend tracker with hard stop ceiling."""

    def __init__(self, max_budget_usd: float, initial_spent_usd: float = 0.0):
        self.max_budget_usd = float(max_budget_usd)
        self.spent_usd = float(initial_spent_usd)
        self._lock = threading.Lock()
        self.budget_exceeded = self.spent_usd >= self.max_budget_usd

    def can_spend(self) -> bool:
        with self._lock:
            return (not self.budget_exceeded) and (self.spent_usd < self.max_budget_usd)

    def add_cost(self, cost_usd: float) -> float:
        with self._lock:
            self.spent_usd += max(0.0, float(cost_usd))
            if self.spent_usd >= self.max_budget_usd:
                self.budget_exceeded = True
            return self.spent_usd


def _extract_reasoning_and_content(message: Dict[str, Any]) -> Tuple[str, str]:
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    reasoning = message.get("reasoning") or ""
    if not reasoning and isinstance(message.get("reasoning_details"), list):
        parts = []
        for item in message["reasoning_details"]:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("summary") or ""))
        reasoning = "\n".join(p for p in parts if p)
    # Also unwrap inline <think>...</think> if model placed reasoning inside content
    if not reasoning and "<think>" in content and "</think>" in content:
        start = content.find("<think>") + len("<think>")
        end = content.find("</think>")
        reasoning = content[start:end].strip()
        content = (content[: content.find("<think>")] + content[end + len("</think>") :]).strip()
    return str(content), str(reasoning)


def _estimate_fallback_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """Conservative fallback ($3/1M in, $15/1M out) if OpenRouter omits usage.cost."""
    return (prompt_tokens * 3.0 + completion_tokens * 15.0) / 1_000_000.0


def call_openrouter_chat(
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 2048,
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    disable_reasoning: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    timeout_s: int = 120,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/qemqemqem/JSTR",
        "X-Title": "JSTR-CoT-RASP-Eval",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_reasoning:
        payload["reasoning"] = {"enabled": False}
    elif reasoning_budget is not None:
        payload["reasoning"] = {"max_tokens": int(reasoning_budget), "exclude": False}
    elif reasoning_effort is not None:
        payload["reasoning"] = {"effort": str(reasoning_effort), "exclude": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    sess = session or requests
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = sess.post(OPENROUTER_URL, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(min(2 ** attempt * 1.5, 10.0))
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                continue
            if resp.status_code >= 400:
                # Some models reject explicit reasoning.max_tokens; retry once without it if 400
                body_txt = resp.text[:400]
                if "reasoning" in payload and attempt == 0 and resp.status_code == 400:
                    payload.pop("reasoning", None)
                    continue
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {body_txt}")
            return resp.json()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 6.0))
    raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts: {last_err}")


def evaluate_single_record(
    record: Dict[str, object],
    model: str,
    api_key: str,
    budget_tracker: BudgetTracker,
    regime: str = "cot",
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    max_tokens: int = 2048,
    max_tool_turns: int = 10,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
) -> Optional[Dict[str, Any]]:
    if not budget_tracker.can_spend():
        return None

    guide = record["scoring_guide"]
    is_tool_offload = bool(guide.get("tool_offload", False)) and record["task_family"] == "transform_portfolio"
    disable_reasoning = regime == "direct"

    user_prompt = str(record["question"])
    if disable_reasoning:
        # Strip CoT invitation lines so direct (T=0) tests genuine single-pass answering
        user_prompt = re.sub(
            r"\n\n(?:Think carefully|Work through|Trace the state)[^\n]*\n",
            "\n\nAnswer IMMEDIATELY with ONLY the final answer line (zero explanation):\n",
            user_prompt,
        )
        sys_msg = (
            "Output ONLY the single final 'Answer: ...' line immediately. "
            "Do NOT output any reasoning, steps, or explanation."
        )
    else:
        sys_msg = (
            "Do all deliberation cleanly inside your thinking/reasoning trace. "
            "Keep your final visible reply concise (at most a few lines) and end with the exact 'Answer: ...' line."
        )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_prompt},
    ]
    total_cost = 0.0
    total_prompt_toks = 0
    total_completion_toks = 0
    total_reasoning_toks = 0
    all_reasoning_chunks: List[str] = []
    tool_calls_log: List[Dict[str, Any]] = []
    final_content = ""
    error_str: Optional[str] = None
    guide = record.get("scoring_guide") or {}
    if record.get("task_family") == "python_subset":
        cfg_budget = guide.get("tool_call_budget")
        max_tool_calls_total = int(cfg_budget) if cfg_budget is not None else 250
        turns = max(max_tool_turns, max_tool_calls_total + 2) if is_tool_offload else 1
    else:
        max_tool_calls_total = 12
        turns = max_tool_turns if is_tool_offload else 1
    try:
        for _turn in range(turns):
            if not budget_tracker.can_spend():
                error_str = "budget_cap_reached_mid_turn"
                break
            is_last_turn = (_turn == turns - 1)
            allow_tools = is_tool_offload and (not is_last_turn) and (len(tool_calls_log) < max_tool_calls_total)
            if is_tool_offload and is_last_turn and messages[-1].get("role") == "tool":
                messages.append(
                    {
                        "role": "user",
                        "content": "Tool budget exhausted. Output your final 'Answer: ...' line now.",
                    }
                )
            data = chat_fn(
                api_key=api_key,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                reasoning_budget=reasoning_budget,
                reasoning_effort=reasoning_effort,
                disable_reasoning=disable_reasoning,
                tools=EVAL_CANDIDATE_TOOL_SCHEMA if allow_tools else None,
            )
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            rt = int(
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                or usage.get("reasoning_tokens")
                or 0
            )
            cost = usage.get("cost")
            call_cost = float(cost) if cost is not None else _estimate_fallback_cost(pt, ct)

            total_prompt_toks += pt
            total_completion_toks += ct
            total_reasoning_toks += rt
            total_cost += call_cost
            budget_tracker.add_cost(call_cost)

            choices = data.get("choices") or []
            if not choices:
                error_str = "empty_choices"
                break
            msg = choices[0].get("message") or {}
            content, reasoning = _extract_reasoning_and_content(msg)
            if reasoning:
                all_reasoning_chunks.append(reasoning)

            tool_calls = msg.get("tool_calls") or []
            if is_tool_offload and tool_calls:
                messages.append(msg)
                for tc in tool_calls:
                    fn_info = tc.get("function") or {}
                    raw_args = fn_info.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                    sel = parsed_args.get("selected_items") or []
                    if len(tool_calls_log) >= max_tool_calls_total:
                        tool_out = {
                            "valid": False,
                            "error": f"Tool call limit ({max_tool_calls_total}) reached. Provide your final Answer now.",
                        }
                    else:
                        if record.get("task_family") == "python_subset":
                            tool_out = eval_python_subset_tool(record, sel)
                        else:
                            tool_out = eval_candidate_tool(record, sel)
                        tool_calls_log.append({"args": sel, "result": tool_out})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{len(tool_calls_log)}"),
                            "content": json.dumps(tool_out),
                        }
                    )
                continue

            final_content = content
            break
    except Exception as exc:
        error_str = str(exc)

    full_reasoning = "\n".join(all_reasoning_chunks)
    family = str(record["task_family"])
    scorer = TASK_SCORERS[family]
    score_res = scorer(record, final_content)

    trace_audit: Dict[str, Any] = {}
    if family == "transform_portfolio":
        trace_audit = audit_transform_trace(
            record=record,
            response_text=final_content,
            reasoning_text=full_reasoning,
            score_result=score_res,
            reasoning_tokens=total_reasoning_toks or None,
        )
        score_res["error_mode"] = trace_audit["refined_error_mode"]

    return {
        "id": record["id"],
        "slice": record.get("slice", family),
        "task_family": family,
        "model": model,
        "regime": regime,
        "reasoning_budget": reasoning_budget,
        "reasoning_effort": reasoning_effort,
        "tool_offload": is_tool_offload,
        "num_tool_calls": len(tool_calls_log),
        "tool_calls": tool_calls_log,
        "scoring_guide_summary": {
            k: v
            for k, v in guide.items()
            if k not in ("board", "transforms", "steps", "clues", "solution_by_house")
        },
        "metrics": score_res,
        "trace_audit": trace_audit,
        "usage": {
            "prompt_tokens": total_prompt_toks,
            "completion_tokens": total_completion_toks,
            "reasoning_tokens": total_reasoning_toks,
            "cost_usd": total_cost,
        },
        "response_text": final_content,
        "reasoning_text": full_reasoning,
        "error": error_str,
    }


def run_sweep(
    suite_path: str,
    output_path: str,
    model: str,
    regime: str = "cot",
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    max_tokens: int = 2048,
    max_budget_usd: float = 10.0,
    max_workers: int = 6,
    slices: Optional[List[str]] = None,
    limit: Optional[int] = None,
    api_key: Optional[str] = None,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
) -> Dict[str, Any]:
    """Run a budget-capped, resume-safe concurrent sweep over a JSONL suite."""
    key = api_key if api_key is not None else get_openrouter_api_key()
    records = [json.loads(line) for line in Path(suite_path).read_text().splitlines() if line.strip()]
    if slices:
        slice_set = set(slices)
        records = [r for r in records if r.get("slice") in slice_set or r.get("task_family") in slice_set]
    if limit is not None:
        records = records[:limit]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    prior_spend = 0.0
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("model") == model
                and row.get("regime") == regime
                and row.get("reasoning_budget") == reasoning_budget
                and row.get("error") is None
            ):
                done_ids.add(row["id"])
            prior_spend += float((row.get("usage") or {}).get("cost_usd") or 0.0)

    pending = [r for r in records if r["id"] not in done_ids]
    tracker = BudgetTracker(max_budget_usd=max_budget_usd, initial_spent_usd=0.0)
    write_lock = threading.Lock()
    completed = 0
    errors = 0

    with open(out_file, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    evaluate_single_record,
                    rec,
                    model,
                    key,
                    tracker,
                    regime,
                    reasoning_budget,
                    reasoning_effort,
                    max_tokens,
                    10,
                    chat_fn,
                )
                for rec in pending
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                with write_lock:
                    fout.write(json.dumps(res) + "\n")
                    fout.flush()
                    completed += 1
                    if res.get("error"):
                        errors += 1

    return {
        "model": model,
        "regime": regime,
        "reasoning_budget": reasoning_budget,
        "output_path": str(out_file),
        "total_in_suite": len(records),
        "skipped_resumed": len(done_ids),
        "newly_completed": completed,
        "errors": errors,
        "session_spend_usd": round(tracker.spent_usd, 6),
        "prior_file_spend_usd": round(prior_spend, 6),
        "budget_cap_hit": tracker.budget_exceeded,
    }


def main():
    parser = argparse.ArgumentParser(description="Run budget-capped JSTR evaluations via OpenRouter")
    parser.add_argument("--suite", default="results/pilot_suite.jsonl")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-m", "--model", required=True, help="OpenRouter model slug (e.g. qwen/qwen3-8b)")
    parser.add_argument("--regime", choices=["direct", "cot", "reasoning"], default="cot")
    parser.add_argument("--reasoning_budget", type=int, default=None)
    parser.add_argument("--reasoning_effort", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_budget_usd", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--slices", type=str, default=None, help="Comma-separated slice filter")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    slice_list = [s.strip() for s in args.slices.split(",") if s.strip()] if args.slices else None
    summary = run_sweep(
        suite_path=args.suite,
        output_path=args.output,
        model=args.model,
        regime=args.regime,
        reasoning_budget=args.reasoning_budget,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_budget_usd=args.max_budget_usd,
        max_workers=args.workers,
        slices=slice_list,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
