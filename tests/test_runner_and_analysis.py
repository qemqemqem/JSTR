import json
from pathlib import Path

import pytest

from jstr.analysis.report import generate_full_report
from jstr.analysis.trace_audit import audit_transform_trace
from jstr.runner.openrouter import BudgetTracker, run_sweep
from jstr.runner.suite import build_pilot_suite
from jstr.tasks.transform_portfolio import TransformPortfolioTask, score_transform_portfolio_response


def test_trace_audit_detects_optimizers_curse():
    task = TransformPortfolioTask.generate(
        num_items=8, set_size=3, c_depth=4, c_worlds=1, frustration=0.8, min_greedy_gap=4.0, seed=77
    )
    rec = task.to_record("audit_1")
    opt = [f"f{i}" for i in task.exact_stats.opt_indices]
    sub = [f"f{i}" for i in task.exact_stats.seq_greedy_indices]
    opt_true = task.exact_stats.opt_score
    sub_true = task.exact_stats.seq_greedy_score

    # Simulated trace: model finds S*, under-scores it, over-scores suboptimal set, and picks suboptimal!
    reasoning = (
        f"Let's test ({', '.join(opt)}) -> score = {int(opt_true - 10)}.\n"
        f"Now test ({', '.join(sub)}) -> score = {int(sub_true + 15)}.\n"
        f"Since {int(sub_true + 15)} > {int(opt_true - 10)}, pick {', '.join(sub)}."
    )
    response = f"Answer: {', '.join(sub)}"
    score_res = score_transform_portfolio_response(rec, response)
    audit = audit_transform_trace(rec, response, reasoning, score_res, reasoning_tokens=200)

    assert audit["num_candidates_in_trace"] == 2
    assert audit["recall_at_trace"] == 1.0
    assert audit["post_decision_surprise"] == pytest.approx(15.0)
    assert audit["self_score_mae"] == pytest.approx(12.5)
    assert audit["refined_error_mode"] == "optimizers_curse"


def test_openrouter_runner_tool_offload_budget_cap_and_report(tmp_path):
    suite_file = tmp_path / "mini_suite.jsonl"
    manifest = build_pilot_suite(
        output_path=str(suite_file),
        seed=12,
        n_transform=2,
        n_zebra=2,
        n_match_k=2,
        n_depth=2,
    )
    assert manifest["counts"]["total"] > 20

    # Mock OpenRouter chat endpoint that exercises tool calling on tool_offload prompts
    call_counter = {"n": 0}

    def mock_chat(api_key, model, messages, tools=None, **kwargs):
        call_counter["n"] += 1
        if tools and len(messages) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning": "Let me call eval_candidate on f1, f2, f3.",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "eval_candidate",
                                        "arguments": json.dumps({"selected_items": ["f1", "f2", "f3"]}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cost": 0.002},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Answer: f1, f2, f3",
                        "reasoning": "Testing (f1, f2, f3) -> score = 42.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 50, "reasoning_tokens": 30, "cost": 0.005},
        }

    out_jsonl = tmp_path / "run_mock.jsonl"
    # Test hard budget cap enforcement (stops after ~$0.03)
    res_capped = run_sweep(
        suite_path=str(suite_file),
        output_path=str(out_jsonl),
        model="mock/model-a",
        regime="reasoning",
        reasoning_budget=512,
        max_budget_usd=0.03,
        max_workers=1,
        api_key="test-key",
        chat_fn=mock_chat,
    )
    assert res_capped["budget_cap_hit"] is True
    assert res_capped["session_spend_usd"] <= 0.04
    first_done = res_capped["newly_completed"]

    # Resume with generous cap and finish the suite cleanly
    res_full = run_sweep(
        suite_path=str(suite_file),
        output_path=str(out_jsonl),
        model="mock/model-a",
        regime="reasoning",
        reasoning_budget=512,
        max_budget_usd=5.0,
        max_workers=2,
        api_key="test-key",
        chat_fn=mock_chat,
    )
    assert res_full["skipped_resumed"] == first_done
    assert res_full["newly_completed"] + res_full["skipped_resumed"] == manifest["counts"]["total"]

    # Verify tool_offload rows actually executed tool calls
    rows = [json.loads(l) for l in out_jsonl.read_text().splitlines()]
    tool_rows = [r for r in rows if r["tool_offload"]]
    assert len(tool_rows) > 0
    assert all(r["num_tool_calls"] >= 1 for r in tool_rows)

    # Verify end-to-end report + figure generation
    rep_dir = tmp_path / "report"
    rep = generate_full_report([out_jsonl], rep_dir)
    assert len(rep["reports"]) == 1
    assert (rep_dir / "summary.md").exists()
    assert (rep_dir / "summary.json").exists()
    assert (rep_dir / "pilot_results.png").exists()
