# Joint Selection Under Resource-Bounded CoT-RASP: A Mechanistic Theory of Reasoning Cliffs

*(1-Page Formal Paper Outline — References in [`paper/references.md`](./references.md))*

---

## 1. Abstract & Positioning

In **Richardson et al. (ICLR 2026)**, we showed that stronger LLMs do not fail randomly on formal reasoning—their errors converge onto structured, ETR-predicted human fallacies (focal-world collapse on disjunctive alternatives). Yet *why* transformers produce these structured collapses—and how they generalize from deductive logic to combinatorial search and complex multi-step evaluation—remains open. Prior work either proves that unbounded Chain-of-Thought (CoT) is asymptotically Turing-complete (*CoT C-RASP*, *Merrill & Sabharwal*) or documents empirical accuracy cliffs against coarse puzzle size (*ZebraLogic*).

We bridge both literatures with the **Joint Selection Theory of Reasoning (JSTR)** formalized via **Resource-Bounded CoT-RASP**, $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$: an iterated causal RASP-L/C-RASP machine with layer depth $L$, residual width $W$, CoT token budget $T_{\max}$, and per-step/shortcut error $\varepsilon$. We factor reasoning difficulty into **Selection Breadth** ($N_{\text{eff}}$) and **Single-Candidate Evaluation Complexity** ($c$), decomposing $c$ into three orthogonal axes:
- **$c_{\text{depth}}$ (Sequential Depth):** serial state transitions in a single world (combat ticks in an Autobattler, multi-round Dinner Party rules, $S_5$ composition, propagation chains).
- **$c_{\text{worlds}}$ (Alternative Worlds, *via ETR*):** disjunctive branches or uncertain matchups that must be held open simultaneously (ETR disjunctions, uncertain Autobattler opponents, Zebra branching).
- **$c_{\text{arity}}$ (Local Coupling / Aggregation Width):** within-step interaction order $d$ and term count driving counting/arithmetic precision.

**Core Claim:** Under finite CoT budgets, exact search obeys a **multiplicative Breadth $\times$ Evaluation-Complexity law** ($T^* = \Theta(N_{\text{eff}} \cdot c_{\text{worlds}} \cdot c_{\text{depth}}/L)$). This predicts **both where and how** frontier LLMs fail: carving a **multiplicative iso-budget frontier** ($N_{\text{eff}} \cdot c \approx \text{const}$, a rectangular hyperbola in 2D complexity space) in complex-evaluation domains (Autobattler / Dinner Party), triggering an **endogenous within-trace Optimizer's Curse** when breadth steals tokens from candidate simulation (`recall@trace >> accuracy`), splitting fixed-size **Zebra grids** cleanly at the propagation-to-branching transition (`backtracks = 0` vs. `> 0`), and concentrating stronger models' remaining errors into theoretically predicted collapse modes.

---

## 2. Formal Framework: $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$

Let a task require finding $S^* = \arg\max_{S \in \mathcal{F}} f(S)$ (or a satisfying assignment $f(S)=1$). Define:
- **Effective Breadth $N_{\text{eff}}(n, k, d, \Delta_{\text{greedy}})$:** coupled candidates/branches surviving single-pass RASP-L pruning, where $\Delta_{\text{greedy}} = f^* - f_{\text{greedy}}$ measures frustration.
- **Evaluation Cost $C_{\text{eval}}(c_{\text{depth}}, c_{\text{worlds}}, c_{\text{arity}})$:** tokens required by an $(L, W)$-bounded RASP-L step machine to evaluate one candidate $S$ exactly.

### Three Formal Propositions
1. **Proposition 1 (Single-Pass RASP-L Boundary, $T=0$):** Fixed-$(L, W)$ RASP-L solves modular selection ($d=1$), pairwise matching ($k=2$), and propagation-only Zebra (`backtracks = 0`) of propagation depth $D \le O(L)$ (explicit RASP-L programs in Appendix A). It provably fails once **either** the **Width Wall** is crossed ($k \ge 3$ Match-$k$, $\Delta_{\text{greedy}} > 0$, `backtracks > 0`, or $c_{\text{worlds}} > W$) **or** the **Depth Wall** is crossed ($c_{\text{depth}} > L$).
2. **Proposition 2 (Multiplicative Token Scaling Under Exact CoT, $\varepsilon = 0$):** Serializing both search and single-candidate verification requires:
   $$T^* \;=\; \Theta\!\left(N_{\text{eff}} \;\times\; c_{\text{worlds}} \;\times\; \max\!\left(1,\, \frac{c_{\text{depth}}}{L}\right)\right)$$
   *Special cases:* linear $O(c_{\text{depth}})$ for $S_5$ and `backtracks=0` Zebra ($N_{\text{eff}} = c_{\text{worlds}} = 1$); $\Theta(\binom{n}{k-1})$ for Match-$k$ ($c=O(1)$); multiplicative blow-up when both breadth and evaluation depth/worlds grow (Autobattler / multi-round Dinner Party).
3. **Proposition 3 (Finite-Budget Cliffs & Heuristic Collapses, $\varepsilon > 0, T \le T_{\max}$):**
   - *Satisfaction cliff (Set, Zebra):* Serial step error $\varepsilon$ yields survival $(1-\varepsilon)^{T^*}$, causing an abrupt cliff near $T^* \sim 1/\varepsilon$—predicting `backtracks > 0` Zebra cliffs sharply earlier than `backtracks = 0` Zebra at **identical grid size $N \times M$**.
   - *Breadth–Depth Trade-off & Optimizer's Curse (Autobattler, Dinner Party):* Testing $M$ candidates within budget $T_{\max}$ allocates $T_{\max}/M$ tokens per candidate. Increasing $M$ forces shortcutting of $c_{\text{depth}}/c_{\text{worlds}}/c_{\text{arity}}$, injecting estimation noise $\hat{f}(S_i) = f(S_i) + \varepsilon_i$ so $\arg\max_i \hat{f}(S_i)$ suffers the **Optimizer's Curse** (Smith & Winkler, 2006)—selecting the largest upward error rather than $S^*$.

---

## 3. Four Non-Redundant Model Organisms

| Organism | Breadth ($N_{\text{eff}}$) | Eval Complexity ($c_{\text{depth}}, c_{\text{worlds}}, c_{\text{arity}}$) | Controlled Knobs & Exact Metrics |
| :--- | :--- | :--- | :--- |
| **1. Match-$k$ (Set = $k=3$)** | High ($\binom{n}{k-1}$) | $(1,\, 1,\, k)$ | $k \in \{2,3,4,5\}$, board size $n$, planted near-sets; `exact_match`, `fell_for_near_set` |
| **2. $S_5$ State Tracking ($k=1$)** | $1$ | $(L,\, 1,\, 2)$ | Depth $L \in \{2..32\}$, $S_5$ ($\mathsf{NC}^1$) vs. $\mathbb{Z}_5$ ($\mathsf{TC}^0$); `exact_match` |
| **3. Stratified Zebra** | $1$ vs. branching | $(D,\, B,\, 2)$ | Matched $N \times M$ & clue count, stratified by exact CP solver `backtracks = 0` vs. `> 0` |
| **4. Autobattler / Hypergraph** | High ($\Delta_{\text{greedy}} > 0$) | $(T_{\text{ticks}},\, W_{\text{alt}},\, d)$ | Degree $d \in \{1,2,3\}$, frustration $\Delta_{\text{greedy}}$, ticks $c_{\text{depth}}$, uncertain matchups $c_{\text{worlds}}$; exact $\rho_{\text{greedy}} = \frac{f(S)-f_{\text{greedy}}}{f^*-f_{\text{greedy}}}$ & trace-parsed $|\hat{f}(S)-f(S)|$ |

---

## 4. Experimental Design & Falsifiable Predictions

- **Models / Regimes (4):** (i) Autoregressive direct (no CoT), (ii) Prompted CoT, (iii) RL-trained reasoning across explicit thinking-token budgets $T_{\max}$ (replacing noisy pre-generated CoT prefixes), and (iv) Parallel / discrete-diffusion LLMs (e.g., LLaDA; testing both the parallel-refinement hypothesis and *The Flexibility Trap* of Ni et al., ICML 2026, where arbitrary-order decoding bypasses high-uncertainty fork tokens).
- **Primary Diagnostics:**
  1. **Joint-vs-Depth Dissociation Index (JDI):** $\text{Score}_{\text{joint}} - \text{Score}_{\text{depth}}$ across decoding regimes.
  2. **Iso-Grid Zebra Split:** At *fixed* $N \times M$, `backtracks = 0` exhibits linear token scaling and gradual decay; `backtracks > 0` exhibits super-linear token blow-up and an abrupt cliff.
  3. **Multiplicative Scaling & Trace Audit (Autobattler / Dinner Party):** Directly parse candidates $M$ and self-scored values $\hat{f}(S_i)$ from CoT traces to verify (a) $T^* \propto N_{\text{eff}} \cdot c_{\text{depth}} \cdot c_{\text{worlds}}$, (b) ETR focal-world omission as $c_{\text{worlds}}$ grows (connecting to Richardson & Koralus, ICLR 2026), and (c) Optimizer's Curse ($\mathbb{E}[\hat{f}(\hat{S}) - f(\hat{S})] > 0$, cf. Smith & Winkler 2006; Gao et al. 2023) as $T_{\max}/M$ drops below $c$.
- **What Would Falsify Our Theory:** (a) No accuracy/token-slope separation between `backtracks = 0` and `backtracks > 0` Zebra at matched $N \times M$; (b) No-CoT transformers solving $k \ge 3$ Match-$k$ without width scaling; (c) CoT token usage scaling additively ($N_{\text{eff}} + c$) rather than multiplicatively ($N_{\text{eff}} \cdot c$) on Autobattler/Dinner Party.
