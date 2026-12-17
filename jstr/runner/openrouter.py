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
from jstr.tasks import (
    TASK_SCORERS,
    eval_candidate_tool,
    eval_python_binary_tool,
    eval_python_subset_tool,
)
from jstr.tasks.python_binary import estimate_text_tokens

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
STANDARD_REASONING_MAX_TOKENS = 65536
DEFAULT_FORCED_FALLBACK_TOKENS = 512


def default_reasoning_params(
    model: str,
    regime: str,
    reasoning_budget: Optional[int],
    reasoning_effort: Optional[str],
) -> Tuple[Optional[int], Optional[str], bool]:
    """
    Resolve model-aware OpenRouter reasoning parameters without conflating
    mutually exclusive `effort` vs. `max_tokens` fields:
      - `direct` regime disables reasoning.
      - Explicit caller overrides (`reasoning_budget` or `reasoning_effort`) are honored verbatim.
      - OpenAI effort-based models (`gpt-oss`, `o1`/`o3`/`o4`) default to `effort='high'`.
      - All other reasoning models leave both `None` (enabling uncapped reasoning up to `max_tokens`).
    """
    if regime == "direct":
        return None, None, True
    if reasoning_budget is not None or reasoning_effort is not None:
        return reasoning_budget, reasoning_effort, False
    ml = model.lower()
    if any(tok in ml for tok in ("gpt-oss", "/o1", "/o3", "/o4")):
        return None, "high", False
    return None, None, False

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

# Same schema, marked unusable: the "dummy tool" control attaches it so the chat template matches
# the tool arms while the prompt is the No-Tool prompt word for word.
DISABLED_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            **EVAL_CANDIDATE_TOOL_SCHEMA[0]["function"],
            "description": "Disabled in this condition: always returns an error and no score.",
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
    max_tokens: int = STANDARD_REASONING_MAX_TOKENS,
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    disable_reasoning: bool = False,
    enable_reasoning: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    timeout_s: int = 600,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
    provider_prefs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/qemqemqem/JSTR",
        "X-Title": "JSTR-Eval",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if provider_prefs:
        payload["provider"] = provider_prefs
    if disable_reasoning:
        payload["reasoning"] = {"enabled": False}
    elif reasoning_budget is not None:
        payload["reasoning"] = {"max_tokens": int(reasoning_budget), "exclude": False}
    elif reasoning_effort is not None:
        payload["reasoning"] = {"effort": str(reasoning_effort), "exclude": False}
    elif enable_reasoning:
        payload["reasoning"] = {"enabled": True, "exclude": False}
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
    regime: str = "reasoning",
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    max_tokens: int = STANDARD_REASONING_MAX_TOKENS,
    max_tool_turns: int = 10,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
    forced_fallback_tokens: int = DEFAULT_FORCED_FALLBACK_TOKENS,
    provider_prefs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not budget_tracker.can_spend():
        return None

    guide = record["scoring_guide"]
    is_tool_offload = bool(guide.get("tool_offload", False)) and record["task_family"] in (
        "transform_portfolio",
        "python_subset",
        "python_binary",
    )
    eff_budget, eff_effort, disable_reasoning = default_reasoning_params(
        model=model,
        regime=regime,
        reasoning_budget=reasoning_budget,
        reasoning_effort=reasoning_effort,
    )
    enable_reasoning = (not disable_reasoning) and (eff_budget is None) and (eff_effort is None)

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
    total_tool_resp_toks_est = 0
    per_turn_usage: List[Dict[str, Any]] = []
    all_reasoning_chunks: List[str] = []
    tool_calls_log: List[Dict[str, Any]] = []
    final_content = ""
    last_finish_reason: Optional[str] = None
    last_provider: Optional[str] = None
    error_str: Optional[str] = None
    hit_total_budget = False
    guide = record.get("scoring_guide") or {}
    total_token_budget: Optional[int] = (
        int(guide["total_token_budget"]) if guide.get("total_token_budget") is not None else None
    )
    if record.get("task_family") == "python_binary":
        cfg_budget = guide.get("tool_call_budget")
        n_subs = int((guide.get("exact_stats") or {}).get("num_subsets") or 64)
        max_tool_calls_total = int(cfg_budget) if cfg_budget is not None else min(500, n_subs + 4)
        turns = min(60, max(max_tool_turns, 40)) if is_tool_offload else 1
    elif record.get("task_family") == "python_subset":
        cfg_budget = guide.get("tool_call_budget")
        n_subs = int((guide.get("exact_stats") or {}).get("num_subsets") or 60)
        max_tool_calls_total = int(cfg_budget) if cfg_budget is not None else min(100, n_subs + 4)
        turns = min(25, max(max_tool_turns, max_tool_calls_total + 2)) if is_tool_offload else 1
    else:
        max_tool_calls_total = 12
        turns = max_tool_turns if is_tool_offload else 1
    try:
        for _turn in range(turns):
            if not budget_tracker.can_spend():
                error_str = "budget_cap_reached_mid_turn"
                break
            episode_tokens_spent = total_completion_toks + total_tool_resp_toks_est
            if total_token_budget is not None and episode_tokens_spent >= total_token_budget:
                hit_total_budget = True
                break
            turn_max_tokens = (
                min(max_tokens, max(64, total_token_budget - episode_tokens_spent))
                if total_token_budget is not None
                else max_tokens
            )
            is_last_turn = (_turn == turns - 1)
            budget_hit = len(tool_calls_log) >= max_tool_calls_total
            allow_tools = is_tool_offload and (not is_last_turn) and (not budget_hit)
            if is_tool_offload and (is_last_turn or budget_hit) and messages[-1].get("role") == "tool":
                messages.append(
                    {
                        "role": "user",
                        "content": "Tool budget exhausted. Output your final 'Answer: ...' line now.",
                    }
                )
            chat_kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "model": model,
                "messages": messages,
                "max_tokens": turn_max_tokens,
                "reasoning_budget": eff_budget,
                "reasoning_effort": eff_effort,
                "disable_reasoning": disable_reasoning,
                "enable_reasoning": enable_reasoning,
                "tools": (
                    (DISABLED_TOOL_SCHEMA if guide.get("tool_verbosity") == "disabled" else EVAL_CANDIDATE_TOOL_SCHEMA)
                    if allow_tools
                    else None
                ),
            }
            if provider_prefs is not None:
                chat_kwargs["provider_prefs"] = provider_prefs
            data = chat_fn(**chat_kwargs)
            if data.get("provider"):
                last_provider = str(data.get("provider"))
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
            last_finish_reason = choices[0].get("finish_reason")
            msg = choices[0].get("message") or {}
            content, reasoning = _extract_reasoning_and_content(msg)
            if reasoning:
                all_reasoning_chunks.append(reasoning)

            tool_calls = msg.get("tool_calls") or []
            turn_tool_resp_chars = 0
            turn_tool_resp_toks = 0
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
                        if record.get("task_family") == "python_binary":
                            tool_out = eval_python_binary_tool(record, sel)
                        elif record.get("task_family") == "python_subset":
                            tool_out = eval_python_subset_tool(record, sel)
                        else:
                            tool_out = eval_candidate_tool(record, sel)
                        tool_calls_log.append({"args": sel, "result": tool_out})
                    tool_json = json.dumps(tool_out)
                    turn_tool_resp_chars += len(tool_json)
                    turn_tool_resp_toks += estimate_text_tokens(tool_json)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{len(tool_calls_log)}"),
                            "content": tool_json,
                        }
                    )
                total_tool_resp_toks_est += turn_tool_resp_toks
                per_turn_usage.append(
                    {
                        "turn": _turn,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "reasoning_tokens": rt,
                        "tool_calls_in_turn": len(tool_calls),
                        "tool_resp_chars": turn_tool_resp_chars,
                        "tool_resp_tokens_est": turn_tool_resp_toks,
                        "finish_reason": last_finish_reason,
                    }
                )
                if (
                    total_token_budget is not None
                    and (total_completion_toks + total_tool_resp_toks_est) >= total_token_budget
                ):
                    hit_total_budget = True
                    break
                continue

            per_turn_usage.append(
                {
                    "turn": _turn,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "tool_calls_in_turn": 0,
                    "tool_resp_chars": 0,
                    "tool_resp_tokens_est": 0,
                    "finish_reason": last_finish_reason,
                }
            )
            final_content = content
            break
    except Exception as exc:
        error_str = str(exc)

    full_reasoning = "\n".join(all_reasoning_chunks)
    family = str(record["task_family"])
    scorer = TASK_SCORERS[family]
    raw_score_res = scorer(record, final_content)
    score_res = raw_score_res
    hit_token_cap = (last_finish_reason == "length") or hit_total_budget
    used_forced_fallback = False
    raw_metrics_saved: Optional[Dict[str, Any]] = None
    raw_response_text: Optional[str] = None

    # Forced-answer fallback (512 tokens) ONLY when a reasoning run hits the token ceiling/budget
    # or exhausts tokens inside <think> without producing a parseable final answer.
    if (
        error_str is None
        and not raw_score_res.get("parse_ok")
        and not disable_reasoning
        and forced_fallback_tokens > 0
        and (hit_token_cap or (not final_content.strip() and bool(full_reasoning.strip())))
        and budget_tracker.can_spend()
    ):
        tool_summary_lines = [
            f"  eval_candidate({tc['args']}) -> {tc['result'].get('score', tc['result'])}"
            for tc in tool_calls_log[-40:]
        ]
        summary_block = ""
        if tool_summary_lines:
            summary_block = "Tool calls observed so far:\n" + "\n".join(tool_summary_lines) + "\n\n"
        partial_assistant = (summary_block + (full_reasoning[-28000:] if full_reasoning else final_content)).strip()
        fb_msgs = [
            {
                "role": "system",
                "content": (
                    "Output your final 'Answer: ...' line cleanly right now based on your partial reasoning and tool results. "
                    "Do not restart the full derivation."
                ),
            },
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": partial_assistant},
            {
                "role": "user",
                "content": (
                    "You reached the token budget before stating a final answer. "
                    "Based ONLY on your partial reasoning and tool results above, give your single best final line right now "
                    "in the exact required format 'Answer: ...'."
                ),
            },
        ]
        try:
            fb_data = chat_fn(
                api_key=api_key,
                model=model,
                messages=fb_msgs,
                max_tokens=int(forced_fallback_tokens),
                disable_reasoning=True,
                **({"provider_prefs": provider_prefs} if provider_prefs is not None else {}),
            )
            fb_usage = fb_data.get("usage") or {}
            fb_pt = int(fb_usage.get("prompt_tokens") or 0)
            fb_ct = int(fb_usage.get("completion_tokens") or 0)
            fb_cost = fb_usage.get("cost")
            fb_cost_val = float(fb_cost) if fb_cost is not None else _estimate_fallback_cost(fb_pt, fb_ct)
            total_prompt_toks += fb_pt
            total_completion_toks += fb_ct
            total_cost += fb_cost_val
            budget_tracker.add_cost(fb_cost_val)
            fb_choices = fb_data.get("choices") or []
            if fb_choices:
                fb_content, _ = _extract_reasoning_and_content(fb_choices[0].get("message") or {})
                raw_metrics_saved = dict(raw_score_res)
                raw_response_text = final_content
                final_content = fb_content
                score_res = scorer(record, final_content)
                used_forced_fallback = True
        except Exception:
            pass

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
        "provider": last_provider,
        "regime": regime,
        "max_tokens": max_tokens,
        "reasoning_budget": eff_budget,
        "reasoning_effort": eff_effort,
        "finish_reason": last_finish_reason,
        "hit_token_cap": hit_token_cap,
        "raw_parse_ok": bool(raw_score_res.get("parse_ok")),
        "used_forced_fallback": used_forced_fallback,
        "tool_offload": is_tool_offload,
        "num_tool_calls": len(tool_calls_log),
        "tool_calls": tool_calls_log,
        "scoring_guide_summary": {
            k: v
            for k, v in guide.items()
            if k not in ("board", "transforms", "steps", "clues", "solution_by_house")
        },
        "metrics": score_res,
        "raw_metrics": raw_metrics_saved,
        "trace_audit": trace_audit,
        "usage": {
            "prompt_tokens": total_prompt_toks,
            "completion_tokens": total_completion_toks,
            "reasoning_tokens": total_reasoning_toks,
            "tool_resp_tokens_est": total_tool_resp_toks_est,
            "episode_tokens_est": total_completion_toks + total_tool_resp_toks_est,
            "per_turn_usage": per_turn_usage,
            "cost_usd": total_cost,
        },
        "response_text": final_content,
        "raw_response_text": raw_response_text,
        "reasoning_text": full_reasoning,
        "error": error_str,
    }


def truncate_trace_to_tokens(
    reasoning_text: str,
    total_reasoning_tokens: int,
    target_tokens: int,
    fallback_chars_per_token: float = 2.0,
) -> Tuple[str, bool]:
    """
    Truncate a saved reasoning trace proportionally to `target_tokens`.
    Returns `(prefix_text, reached_full)`.
    """
    if target_tokens <= 0 or not reasoning_text:
        return "", (target_tokens > 0 and not reasoning_text)
    if total_reasoning_tokens > 0:
        if target_tokens >= total_reasoning_tokens:
            return reasoning_text, True
        cut_chars = max(1, int(len(reasoning_text) * (target_tokens / total_reasoning_tokens)))
    else:
        cut_chars = int(target_tokens * fallback_chars_per_token)
        if cut_chars >= len(reasoning_text):
            return reasoning_text, True
    prefix = reasoning_text[:cut_chars]
    last_ws = max(prefix.rfind("\n"), prefix.rfind(" "))
    if last_ws > int(cut_chars * 0.85):
        prefix = prefix[:last_ws]
    return prefix.rstrip(), False


def evaluate_prefix_truncation(
    record: Dict[str, Any],
    base_result: Dict[str, Any],
    target_tokens: int,
    model: str,
    api_key: str,
    budget_tracker: BudgetTracker,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
) -> Optional[Dict[str, Any]]:
    """
    Silent prefix-cutoff intervention (`first-T-tokens` of the model's OWN trace):
    Feeds the first `target_tokens` of `base_result['reasoning_text']` back to the
    same model with reasoning disabled and forces an immediate final 'Answer: ...'.
    If `target_tokens >= full reasoning length` and base_result parsed cleanly,
    reuses the exact full result with zero extra API spend.
    """
    if not budget_tracker.can_spend():
        return None

    family = str(record["task_family"])
    scorer = TASK_SCORERS[family]
    base_reasoning = str(base_result.get("reasoning_text") or "")
    base_usage = base_result.get("usage") or {}
    base_rtoks = int(base_usage.get("reasoning_tokens") or base_usage.get("completion_tokens") or 0)
    prefix_text, reached_full = truncate_trace_to_tokens(base_reasoning, base_rtoks, target_tokens)

    if reached_full and (base_result.get("metrics") or {}).get("parse_ok"):
        return {
            "id": f"{record['id']}__silent_T{target_tokens}",
            "base_id": record["id"],
            "task_family": family,
            "slice": "silent_prefix_cutoff",
            "model": model,
            "condition": "silent_prefix",
            "target_tokens": target_tokens,
            "reached_full": True,
            "prefix_chars": len(base_reasoning),
            "response_text": base_result.get("response_text", ""),
            "metrics": dict(base_result["metrics"]),
            "error": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0},
        }

    user_prompt = str(record["question"])
    sys_msg = (
        "Output ONLY the single final 'Answer: ...' line immediately. "
        "Do NOT include any explanation, scratchpad, or extra text."
    )
    if target_tokens <= 0:
        messages = [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": user_prompt + "\n\nAnswer IMMEDIATELY with ONLY the final 'Answer: ...' line:",
            },
        ]
    else:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": prefix_text},
            {
                "role": "user",
                "content": (
                    "Your thinking time is up. Based ONLY on your partial reasoning above, "
                    "output your single best final line right now in the exact format 'Answer: f1, f2, ...'."
                ),
            },
        ]

    final_content = ""
    error_str: Optional[str] = None
    pt = ct = rt = 0
    call_cost = 0.0
    try:
        data = chat_fn(
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=64,
            disable_reasoning=True,
        )
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        rt = int(usage.get("reasoning_tokens") or 0)
        cost = usage.get("cost")
        call_cost = float(cost) if cost is not None else _estimate_fallback_cost(pt, ct)
        budget_tracker.add_cost(call_cost)
        choices = data.get("choices") or []
        if choices:
            final_content, _ = _extract_reasoning_and_content(choices[0].get("message") or {})
        else:
            error_str = "empty_choices"
    except Exception as exc:
        error_str = str(exc)

    score_res = scorer(record, final_content)
    return {
        "id": f"{record['id']}__silent_T{target_tokens}",
        "base_id": record["id"],
        "task_family": family,
        "slice": "silent_prefix_cutoff",
        "model": model,
        "condition": "silent_prefix",
        "target_tokens": target_tokens,
        "reached_full": False,
        "prefix_chars": len(prefix_text),
        "response_text": final_content,
        "metrics": score_res,
        "error": error_str,
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "cost_usd": round(call_cost, 6),
        },
    }


def evaluate_informed_budget(
    record: Dict[str, Any],
    target_tokens: int,
    model: str,
    api_key: str,
    budget_tracker: BudgetTracker,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
) -> Optional[Dict[str, Any]]:
    """
    Informed thinking-budget intervention:
    Explicitly tells the model in advance that it has approximately `target_tokens`
    of thinking budget to work with, enforces a hard cap at `target_tokens + 96`
    completion tokens, and (if truncated before outputting 'Answer: ...') performs
    one cheap forced-answer extraction turn so we always obtain a clean pick.
    """
    if not budget_tracker.can_spend():
        return None

    family = str(record["task_family"])
    scorer = TASK_SCORERS[family]
    sys_msg = (
        "Do all deliberation cleanly inside your thinking/reasoning trace. "
        "Respect the stated thinking budget by prioritizing high-value candidates, "
        "and end your final visible reply with the exact 'Answer: ...' line."
    )
    budget_note = (
        f"\n\nIMPORTANT BUDGET CONSTRAINT: You have a strict thinking budget of approximately "
        f"{target_tokens} tokens before you will be cut off. Prioritize strategically so you "
        f"identify your best candidate subset within {target_tokens} tokens, then output your "
        f"final 'Answer: ...' line."
    )
    user_prompt = str(record["question"]) + budget_note
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_prompt},
    ]

    total_cost = 0.0
    total_pt = total_ct = total_rt = 0
    final_content = ""
    reasoning_text = ""
    self_finished = False
    error_str: Optional[str] = None

    try:
        data = chat_fn(
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=int(target_tokens) + 96,
            reasoning_budget=int(target_tokens),
            disable_reasoning=False,
        )
        usage = data.get("usage") or {}
        total_pt += int(usage.get("prompt_tokens") or 0)
        total_ct += int(usage.get("completion_tokens") or 0)
        total_rt += int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            or usage.get("reasoning_tokens")
            or 0
        )
        cost = usage.get("cost")
        c1 = float(cost) if cost is not None else _estimate_fallback_cost(total_pt, total_ct)
        total_cost += c1
        budget_tracker.add_cost(c1)

        choices = data.get("choices") or []
        if not choices:
            error_str = "empty_choices"
        else:
            final_content, reasoning_text = _extract_reasoning_and_content(choices[0].get("message") or {})
            first_score = scorer(record, final_content)
            if first_score.get("parse_ok"):
                self_finished = True
            elif budget_tracker.can_spend():
                partial = (reasoning_text + "\n" + final_content).strip()
                extract_msgs = [
                    {
                        "role": "system",
                        "content": "Output ONLY the single final 'Answer: ...' line immediately. Zero explanation.",
                    },
                    {"role": "user", "content": str(record["question"])},
                    {"role": "assistant", "content": partial},
                    {
                        "role": "user",
                        "content": (
                            "Your thinking budget has been reached. Based on your partial reasoning above, "
                            "output ONLY your single best final 'Answer: ...' line right now."
                        ),
                    },
                ]
                data2 = chat_fn(
                    api_key=api_key,
                    model=model,
                    messages=extract_msgs,
                    max_tokens=64,
                    disable_reasoning=True,
                )
                u2 = data2.get("usage") or {}
                pt2 = int(u2.get("prompt_tokens") or 0)
                ct2 = int(u2.get("completion_tokens") or 0)
                total_pt += pt2
                total_ct += ct2
                c2_raw = u2.get("cost")
                c2 = float(c2_raw) if c2_raw is not None else _estimate_fallback_cost(pt2, ct2)
                total_cost += c2
                budget_tracker.add_cost(c2)
                ch2 = data2.get("choices") or []
                if ch2:
                    final_content, _ = _extract_reasoning_and_content(ch2[0].get("message") or {})
    except Exception as exc:
        error_str = str(exc)

    score_res = scorer(record, final_content)
    return {
        "id": f"{record['id']}__informed_T{target_tokens}",
        "base_id": record["id"],
        "task_family": family,
        "slice": "informed_budget_cutoff",
        "model": model,
        "condition": "informed_budget",
        "target_tokens": target_tokens,
        "self_finished": self_finished,
        "response_text": final_content,
        "reasoning_text": reasoning_text,
        "metrics": score_res,
        "error": error_str,
        "usage": {
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "reasoning_tokens": total_rt,
            "cost_usd": round(total_cost, 6),
        },
    }


def run_sweep(
    suite_path: str,
    output_path: str,
    model: str,
    regime: str = "reasoning",
    reasoning_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    max_tokens: int = STANDARD_REASONING_MAX_TOKENS,
    max_budget_usd: float = 10.0,
    max_workers: int = 6,
    slices: Optional[List[str]] = None,
    limit: Optional[int] = None,
    api_key: Optional[str] = None,
    chat_fn: Callable[..., Dict[str, Any]] = call_openrouter_chat,
    forced_fallback_tokens: int = DEFAULT_FORCED_FALLBACK_TOKENS,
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
    last_provider: Optional[str] = None

    with open(out_file, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    evaluate_single_record,
                    record=rec,
                    model=model,
                    api_key=key,
                    budget_tracker=tracker,
                    regime=regime,
                    reasoning_budget=reasoning_budget,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                    max_tool_turns=10,
                    chat_fn=chat_fn,
                    forced_fallback_tokens=forced_fallback_tokens,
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
                    if res.get("provider"):
                        last_provider = res["provider"]
                    if res.get("error"):
                        errors += 1

    return {
        "model": model,
        "provider": last_provider,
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
    parser.add_argument("--max_tokens", type=int, default=STANDARD_REASONING_MAX_TOKENS)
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
