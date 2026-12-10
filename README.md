# JSTR: Resource-Bounded CoT-RASP & Joint Selection Theory of Reasoning

Formal framework and evaluation suite investigating **why finite-budget Chain-of-Thought (CoT) LLMs hit reasoning cliffs** across four orthogonal model organisms.

See [`paper/outline.md`](./paper/outline.md), [`paper/PLAN.md`](./paper/PLAN.md), [`paper/references.md`](./paper/references.md), and [`paper/OUT_OF_SCOPE.md`](./paper/OUT_OF_SCOPE.md).

---

## Repository Structure

```text
JSTR/
├── jstr/
│   ├── tasks/
│   │   ├── match_k.py              # Organism 1: Generalized Match-k / Set over F_q^m
│   │   ├── sequential_depth.py     # Organism 2: S_5 (NC^1) vs Z_5 (TC^0), k=1 output
│   │   ├── zebra.py                # Organism 3: Fixed-grid AC-3 vs backtracking Zebra
│   │   ├── transform_portfolio.py  # Organism 4: Tiny Python Transform Portfolio (+ Chem transfer skin) & Tool-Offload (c->1)
│   │   └── hypergraph_selection.py # Static d in {1,2,3} exact hypergraph core
│   ├── runner/
│   │   ├── suite.py                # Unified pilot/full suite generator
│   │   └── openrouter.py           # Concurrent budget-capped OpenRouter runner w/ reasoning budgets & tool offload
│   └── analysis/
│       ├── trace_audit.py          # Raw <think> trace auditor (M, recall@trace, MAE, Optimizer's Curse)
│       └── report.py               # H1-H6 diagnostics, AIC/BIC fits, Markdown/JSON reports & 4-panel plots
├── paper/                          # Paper outline, execution plan, 39 verified refs, out-of-scope backlog
├── tests/                          # Unit test suite
└── legacy/                         # Original 2024 exploratory tasks (dinner_party, game_of_set, etr_problems)
```

---

## Quick Start

1. **Put your OpenRouter key in `.env`** (gitignored):
   ```bash
   echo 'OPENROUTER_API_KEY=sk-or-v1-...' > .env
   ```

2. **Generate the unified pilot suite** (all 4 organisms + Tool-Offload `c->1` + Chemistry transfer slice):
   ```bash
   python3 -m jstr.runner.suite -o results/pilot_suite.jsonl
   ```

3. **Run a budget-capped OpenRouter sweep** (resume-safe, hard USD ceiling):
   ```bash
   python3 -m jstr.runner.openrouter \
     --suite results/pilot_suite.jsonl \
     -m qwen/qwen3-8b \
     --regime reasoning \
     --reasoning_budget 2048 \
     --max_budget_usd 6.0 \
     -o results/qwen3_8b.jsonl
   ```

4. **Analyze results & generate plots (H1–H6):**
   ```bash
   python3 -m jstr.analysis.report results/*.jsonl -o results/report
   ```

5. **Run unit tests:**
   ```bash
   python3 -m pytest -v tests/
   ```
