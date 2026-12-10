# JSTR: Joint Selection Theory of Reasoning

## Overview

The **Joint Selection Theory of Reasoning (JSTR)** investigates a specific bottleneck in autoregressive models: **high-order, non-decomposable joint selection**.

When an autoregressive model generates a subset $S = \{x_1, \dots, x_k\}$ left-to-right, $p(x_1, \dots, x_k \mid c) = \prod_{t=1}^k p(x_t \mid x_{<t}, c)$, choosing $x_1$ without Chain-of-Thought requires marginalizing over all valid/optimal completions $x_{2:k}$ inside a fixed-depth forward pass. JSTR formalizes "jointness" along orthogonal mathematical axes rather than conflating simultaneous selection with additive top-$k$ choice or sequential depth:

1. **Interaction Order ($k$ / $d$):** Modular ($d=1$, independent) vs. pairwise ($d=2$, attention-aligned) vs. higher-order ($d, k \ge 3$, crossing the pairwise attention width barrier of Sanford, Hsu, & Telgarsky).
2. **Frustration / Greedy Gap ($\Delta_{\text{greedy}} = f^* - f_{\text{greedy}}$):** How strongly myopic sequential selection fails relative to the exact global optimum $f^*$.
3. **Sequential Depth ($L$) at $k=1$ output:** An explicit *contrast axis* (iterated $S_5$ permutation composition, $\mathsf{NC}^1$-complete) so JSTR makes a falsifiable dissociation prediction between **joint width** and **sequential depth**.

---

## Benchmark Suite

### 1. Generalized Match-$k$ over $\mathbb{F}_q^m$ (`generation/tasks/match_k/`)
Flagship generalization of the card game **SET** ($k=3, q=3, m=4$): given $n$ distinct vectors in $\mathbb{F}_q^m$, find the unique $k$ distinct vectors summing to $\mathbf{0} \pmod q$.
- Sweeps interaction order $k \in \{2, 3, 4, 5\}$ and board size $n$.
- Constructively plants **near-set decoys** (`--num_near_sets`) that match $m-1$ of $m$ coordinates with $(k-1)$ solution cards, creating controlled local-optimum traps while guaranteeing a unique exact solution.
- Metrics: `exact_match`, `fell_for_near_set`, `valid_but_not_present`, `present_but_invalid`.

### 2. Exact Hypergraph Subset Selection (`generation/tasks/hypergraph_selection/`)
Stripped-down mathematical core of `dinner_party`: maximize
$$f(S) = \sum_{i \in S} w_i + \sum_{\{i,j\} \subseteq S} w_{ij} + \sum_{\{i,j,l\} \subseteq S} w_{ijl}$$
over $|S| = k$ items with controlled degree $d \in \{1, 2, 3\}$ and frustration.
- Exhaustively computes exact $f^*$, $f_{\min}$, population $\mu, \sigma$, unary top-$k$, and sequential greedy $f_{\text{greedy}}$.
- Reports the **Jointness Capture Ratio**:
  $$\rho_{\text{greedy}} = \frac{f(S_{\text{model}}) - f_{\text{greedy}}}{f^* - f_{\text{greedy}}}$$
  alongside `exact_optimal`, `beats_greedy`, `exact_percentile`, and `rho_opt`.

### 3. Matched Sequential-Depth Control (`generation/tasks/sequential_depth/`)
Strictly $k=1$ output cardinality with pairwise transitions across depth $L \in \{2, 4, 8, 16\}$:
- `group="s5"`: Iterated $S_5$ permutation composition ($\mathsf{NC}^1$-complete).
- `group="cyclic"`: Iterated shifts in $\mathbb{Z}_5$ ($\mathsf{TC}^0$ solvable control).

### 4. Dissociation & Decoding-Regime Analysis (`evaluation/`)
Evaluates autoregressive direct, prompted CoT, RL-trained reasoning (token-budget scaling), and parallel/diffusion decoding regimes on the unified suite:
- Computes the **Joint-vs-Depth Dissociation Index**:
  $$\text{JDI}(m) = \text{Score}_{\text{joint}}(m) - \text{Score}_{\text{depth}}(m)$$
- Computes selective decoding contrasts ($\Delta\text{JDI}$) and log-token scaling slopes separately for high-order joint tasks vs. sequential-depth controls.

---

## Quick Start

Generate the matched 3-task dissociation suite:
```bash
python3 evaluation/generate_jstr_suite.py -o lm_eval/tasks/jstr_suite -n 10
```

Run `lm-evaluation-harness` across all three tasks:
```bash
bash evaluation/run_jstr_suite.sh -b openai-chat-completions -a model=gpt-4o
```

Analyze dissociation curves across models and decoding regimes:
```bash
python3 evaluation/analyze_dissociation.py \
  --run gpt4o:autoregressive_direct:path/to/direct.jsonl \
  --run gpt4o:autoregressive_cot:path/to/cot.jsonl \
  --run r1:rl_reasoning:path/to/rl.jsonl \
  --run dllm:diffusion_parallel:path/to/diffusion.jsonl \
  -o evaluation/reports/comparison
```

Run the unit test suite:
```bash
PYTHONPATH=. python3 -m pytest -v tests/
```

---

## Legacy Tasks

Original exploratory tasks (`generation/tasks/dinner_party/`, `generation/tasks/game_of_set/`, `generation/tasks/etr_problems/`) remain in the repository for reproducibility.
