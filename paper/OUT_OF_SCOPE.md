# Deliberately Out of Scope (Parking Lot & Future Work)

To keep Paper 1 laser-focused on **Resource-Bounded CoT-RASP and the Multiplicative Breadth × Evaluation-Complexity Law** (preventing scope sprawl like `heuristics/`), this document catalogs high-value ideas we are **intentionally NOT doing in Paper 1**, why we cut them, and when to bring them back.

---

## 1. Alternative Complex-Evaluation Domains
*(Cut to avoid 9-page starvation, thin per-cell eval power, and "benchmark paper" framing; Paper 1 uses Tiny Python Transform Portfolio + a compact isomorphic Chemical Reaction Network transfer slice instead.)*

- **Minimal Symbolic Autobattler / Deckbuilder (TFT / Super Auto Pets lite):** Pick $k$ of $n$ units with `(ATK, HP, 1 trigger)` and simulate $c_{\text{depth}}$ combat ticks against $c_{\text{worlds}}$ enemy comps. *Why cut:* Harder to explain cleanly to ML reviewers than 3-line Python transforms; slightly "gamey." *Resurrect for:* Interactive blog post / visual demo or a game-reasoning workshop paper.
- **Multi-Round Random-Rule Dinner Party (`generation/tasks/dinner_party/`):** Legacy repo domain combining 10 natural-language scoring rules with cross-round host/interest state. *Why cut:* High extraneous English rule-parsing variance and awkward to explain; mathematically superseded by `hypergraph_selection` + `transform_portfolio`. *Status:* Keep in repo as legacy reference only.
- **Microservice / Build-Pipeline Feature Selection:** Choose $k$ of $n$ modules under a resource cap, simulating $c_{\text{depth}}$ DAG pipeline stages across $c_{\text{worlds}}$ traffic/failure scenarios. *Why cut:* Too close to CS/software to serve as a non-code transfer check against Python (Chemical Reaction Network gives cleaner domain separation). *Resurrect for:* Systems / SWE-agent follow-up.
- **Depth-$c$ Boolean / Arithmetic Circuit Switch Selection:** Pick $k$ switches in an explicit depth-$c_{\text{depth}}$ DAG across $c_{\text{worlds}}$ input vectors. *Why cut:* Very abstract/synthetic for empirical ML readers compared to Python transforms, even though it maps 1-to-1 to circuit depth. *Resurrect for:* Pure theory / synthetic transformer training follow-up.
- **Supply-Chain / Inventory Portfolio Optimization:** Pick $k$ warehouses/suppliers and simulate $c_{\text{depth}}$ days of cascading stockouts across $c_{\text{worlds}}$ demand trajectories. *Why cut:* Redundant with Python Transform Portfolio; stronger fit for an Operations Research / Management Science audience (Smith & Winkler's home venue).

---

## 2. Cognitive Science & ETR Deep-Dives
*(Paper 1 mentions Richardson et al., ICLR 2026 and maps ETR's alternative worlds onto $c_{\text{worlds}}$, but does NOT make ETR the headline.)*

- **Full ETR (`PyETR`) + RASP-L Grand Unification Paper:** Formally compiling ETR's molecular-reduction rules and erotetic equilibrium into C-RASP / CoT-RASP programs. *Why cut:* Narrow audience for a flagship NeurIPS/ICLR paper (~50 cognitive-science readers). *Resurrect for:* Dedicated CogSci / Philosophy-of-AI follow-on to Richardson et al. (ICLR 2026).
- **Human Behavioral Baselines Across All 4 Organisms:** Running Prolific/human subjects on Match-$k$, Stratified Zebra, and Python/Chemistry portfolios to test whether humans exhibit the exact same multiplicative $N_{\text{eff}} \cdot c$ frontier and Optimizer's Curse. *Why cut:* IRB/data-collection overhead and dilutes the ML systems/theory core. *Resurrect for:* Cognitive Science / PNAS / Nature Human Behaviour follow-up.
- **Presentation-Order / Premise-Order Ablations Across Combinatorial Tasks:** Permuting unit/clue order in Zebra and Transform Portfolio to test whether focal-branch collapse follows Richardson 2026's premise-order effects. *Why cut:* Nice secondary diagnostic—easy 1-paragraph appendix test if pilot data is suggestive, otherwise defer.

---

## 3. Training & Deep Architectural Studies
*(Cut to keep Paper 1 fast, cheap, and focused on diagnosing frontier/open-weight LLMs + the Tool-Offload law.)*

- **Training Synthetic Transformers from Scratch Across $(L, W)$ Grids:** Classic Zhou et al. (RASP-L) length-generalization sweeps training 2L–16L × 64d–512d models directly on Match-$k$, $S_5$, and stratified Zebra. *Why cut:* Shifts the paper from frontier LLM reasoning to synthetic-transformer training; only resurrect in Paper 1 if `Minitron-4B` hits a 0% noise floor and we really want a causal $(L, W)$ plot.
- **RLVR / SFT Training to Cure the Within-Trace Optimizer's Curse:** Fine-tuning Qwen3-8B with verifier rewards or trace-level calibration penalties so it allocates fewer, exact rollouts instead of noisy wide scans. *Why cut:* Training paper = separate scope and compute budget. *Resurrect for:* High-impact Paper 2 ("Curing the Within-Trace Optimizer's Curse").
- **Full Looped-Transformer vs. Diffusion-LLM vs. Autoregressive Showdown:** Systematic comparison of `LLaDA-8B` / `Dream` / looped transformers (Xu & Sato, ICML 2026; Ni et al., ICML 2026 *The Flexibility Trap*) across all 4 organisms. *Why cut:* Deserves its own architectural comparison paper; keep at most one lightweight `LLaDA-8B` panel in Paper 1 if RunPod budget allows.

---

## 4. Prompting, Search Scaffolds, & External Resampling
*(Cut to avoid turning a mechanistic theory paper into an engineering prompting shootout.)*

- **External Search Scaffolds (Tree-of-Thoughts, MCTS, Beam Search):** Comparing BFS/DFS/MCTS wrappers (Yao et al., 2023) on Zebra and Transform Portfolio. *Why cut:* Well-trodden territory; Paper 1 focuses on *intrinsic* single-trace CoT + the minimal `c -> 1` Tool-Offload intervention.
- **Best-of-$N$ / Majority Voting / Learned PRM Verifiers:** Already thoroughly mapped by Snell et al. (ICLR 2025), Brown et al. (2024), and Stroebl et al. (2024).
- **Rehabilitating `percent_chain_of_thought` with Programmatically Verified Oracle Traces:** Feeding exact oracle candidate breakdowns truncated at candidate boundaries to isolate reading/max-selection from search generation. *Why cut:* Clean control, but unnecessary once we vary the evaluated model's own explicit thinking budget $T_{\max}$ and run the `c -> 1` Tool-Offload intervention.

---

## 5. Mechanistic Interpretability & Internal Probing
*(Strongest Paper 2 follow-on once the behavioral cliffs and trace audits are established!)*

- **Residual-Stream / Hidden-State Probing During CoT:** Extending Mehrafarin & Konstas (`arXiv:2611.24598`) to test whether optimal sets $S^*$ or suppressed alternative worlds ($c_{\text{worlds}}$) are linearly decodable inside `Qwen3-8B` hidden states right before the model commits to a greedy or focal-world collapse.
- **Attention-Head Circuit Localization:** Identifying which heads implement pairwise matching ($k=2$) vs. where attention saturates on $k=3$ Match-$k$ and `backtracks > 0` Zebra forks.
