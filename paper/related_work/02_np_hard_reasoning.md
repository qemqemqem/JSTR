# Related work 02: LLMs and reasoning models on NP-hard / combinatorial problems, and how compute scales with complexity

Literature search done 2026-12-16 for "How LLM Compute Scales on NP-Hard Joint Selection".
Every entry below was checked against its arXiv / proceedings / ACL Anthology page on that date.
"[read: ...]" says what was actually read. "HTML full text (queried)" means the arXiv HTML full text was fetched and searched for specific sections through an automated extractor, not read line by line. Numbers are quoted only where they appeared on a page we fetched.

---

## 1. Synthesis

Almost every complexity-controlled benchmark we found reports accuracy falling as a difficulty knob is turned up: NP-hard task classes (NPHardEval, NPPC), logic grids (ZebraLogic, Faith and Fate), planning puzzles (Illusion of Thinking, PlanBench with o1), natural-language combinatorial optimisation (NLCO), random 3-SAT near the phase transition, and graph colouring. Against that background, finding the unique optimum on 96% of NP-hard joint-selection instances is unusual. Reviewers will read it as "these instances are structurally easy", not "the model beat NP-hardness". The literature already separates worst-case class membership from typical-case hardness: Hazra et al. vary the clause density of random 3-SAT, and ZebraLogic ties o1's hidden-token counts to Z3 solver conflicts. We have no comparable per-instance measure of structural hardness yet. Our non-additivity analysis (an additive model explains a median 35% of score variance) goes further than any benchmark in this set, but it is not the same thing.

On compute scaling we are partly pre-empted. ZebraLogic shows o1's hidden-token counts growing with search-space size on a log axis, which means polynomially in puzzle size rather than exponentially. Estermann and Wattenhofer fit reasoning tokens as linear in Tents grid size. Laber et al. fit output length as a power law in instance size. Tomlinson et al. prove, and observe in GPT-5.2, a lower bound of order n reasoning tokens for some tasks of input size n, with near-linear token use in practice. So "tokens grow polynomially, not exponentially" is not new on its own.

What we found in no paper:
- manipulating description depth (statements per function, s) and search-space size (n, giving 2^n subsets) as orthogonal knobs, and showing that depth dominates thinking tokens;
- calibrating search tokens against the measured cost of evaluating one subset by hand (our "read-throughs");
- trace evidence of static analysis (dead branches, invariants) instead of enumeration, set against Hazra et al.'s report that DeepSeek R1 does in-context tree search with backtracking on 3-SAT.

The main direct contradiction comes from three papers: Shojaee et al., NPPC and Estermann and Wattenhofer (for o3-mini). In each, reasoning effort first rises with complexity and then falls near an accuracy-collapse point. We see no such decline, but the obvious objection is that our grid (n ≤ 14, s ≤ 6) stops short of the collapse point. The planned n = 16–24 extension, focused on the deepest cells where accuracy already dips, is the direct test. Lawsen's critique of Shojaee et al. (output-length limits, unsolvable instances, solution length ≠ difficulty) does not apply to our design: our answer is a short subset, and the instances are filtered for a unique, interior optimum. That rebuttal debate is a good place to explain why our token measure is clean.

---

## 2. Papers (15 core, then 7 secondary)

### Core

**`shojaee2025illusion`**: Parshin Shojaee, Iman Mirzadeh, Keivan Alizadeh, Maxwell Horton, Samy Bengio, Mehrdad Farajtabar (2025). *The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity.* NeurIPS 2025 (per the arXiv comments field; v3 is the camera-ready). https://arxiv.org/abs/2506.06941
[read: abstract page (v3); HTML full text v2 (queried, first ~100k of ~139k characters)]
- **What it shows:** Four puzzles, each with one complexity knob: Tower of Hanoi (disks), Checker Jumping, River Crossing (actor–agent pairs) and Blocks World (blocks). Thinking/non-thinking pairs are compared: Claude 3.7 Sonnet with and without thinking, and DeepSeek-R1 against V3. Accuracy collapses beyond a model-specific complexity. Thinking tokens "initially increase … proportionally with problem complexity", then "begin to reduce" near the collapse point, even though the models are well below their generation limits. Giving the solution algorithm in the prompt did not move the collapse point. On easy instances the models "overthink": they find the answer early and keep exploring.
- **Relation to us:** This is the main **contrast**. Our thinking tokens keep rising with the amount of code and stay nearly flat in 2^n, with 96% accuracy and no decline in effort across our grid. Their complexity knob is solution length (compositional depth), which bundles output length with search; ours separates code depth from search-space size. We must say plainly that we may not yet reach their collapse regime.

**`lawsen2025illusion`**: A. Lawsen (2025). *The Illusion of the Illusion of Thinking* (a comment on Shojaee et al.). arXiv preprint (v1 also listed Claude Opus as co-author; v2 removed it to follow arXiv policy). https://arxiv.org/abs/2506.09250
[read: abstract page; HTML full text v2 (queried)]
- **What it shows:** Argues that the reported collapse largely reflects the experimental setup:
  - Tower of Hanoi move lists cost about 10 tokens per move, so a 64,000-token budget caps solvable N at about 12–13. The author also notes that most models fail before N = 9, so length alone does not explain everything.
  - River Crossing with boat capacity 3 has no solution for N > 5, so models were marked wrong on impossible instances.
  - Solution length is not computational difficulty. Tower of Hanoi needs 2^N − 1 moves with branching factor 1.
  - Asked for a Lua function that prints the N = 15 solution, several frontier models reportedly succeed in under 5,000 tokens. The author flags that too few trials were run.
- **Relation to us:** A **method lesson that supports our design**. Our answer is a short subset, so measured tokens are thinking, not output. Our filters (unique interior optimum, no infeasible instances) avoid the unsolvable-instance trap. His point that description/solution length differs from search difficulty is exactly the distinction our two knobs make.

**`varela2025rethinking`**: Iñaki Dellibarda Varela, Pablo Romero-Sorozabal, Eduardo Rocon, Manuel Cebrian (2025). *Rethinking the Illusion of Thinking.* arXiv preprint. https://arxiv.org/abs/2507.01231
[read: abstract page]
- **What it shows:** Replicates Tower of Hanoi and River Crossing with incremental stepwise prompting and agentic dialogue. Reasoning models still "stumble when complexity rises moderately (around 8 disks)" on Hanoi, so the failures are not only output limits. The River Crossing failures came from unsolvable configurations; restricted to solvable ones, the models handle instances with over 100 agent pairs. The authors describe reasoning models as "stochastic, RL-tuned searchers in a discrete state space."
- **Relation to us:** A **contrast in mechanism**. They frame these models as searchers; our traces show static analysis instead of enumeration. Like Lawsen, they confirm that instance validity matters.

**`estermann2025reasoning`**: Benjamin Estermann, Roger Wattenhofer (2025). *Reasoning Effort and Problem Complexity: A Scaling Analysis in LLMs.* ICLR 2025 Workshop on Reasoning and Planning for LLMs. https://arxiv.org/abs/2503.15113
[read: abstract page; HTML full text v1 (queried)]
- **What it shows:**
  - Uses the Tents puzzle, scalable without limit; the abstract says it has a known linear-time solution. Problem size is the number of grid cells.
  - Reasoning tokens for DeepSeek R1 and o3-mini rise roughly linearly with size, with similar slopes; R1 uses more tokens throughout. The fitted slopes are not reported as numbers.
  - o3-mini's effort peaks around size 100 and then declines. No model solved any puzzle larger than size 100.
  - Higher o3-mini effort settings give steeper slopes.
- **Relation to us:** **Partly pre-empts** the "tokens linear in problem size" shape, and is a precedent for effort plateauing or falling past a critical size. The difference is that Tents, as they frame it, has no exponential search space to be flat in. Cite it as the closest precedent for the shape of our scaling law.

**`lin2025zebralogic`**: Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, Yejin Choi (2025). *ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning.* ICML 2025. https://arxiv.org/abs/2502.01100
[read: abstract page; HTML full text v2 (queried: §2.5, §6.1, App. C.3, Table 1)]
- **What it shows:** Logic grid puzzles with search space (N!)^M, bucketed Small / Medium / Large / X-Large.
  - Accuracy falls with search space, the "curse of complexity". o1-full scores 97.2 / 92.1 / 78.0 / 42.5 and DeepSeek-R1 98.4 / 95.7 / 73.5 / 28.5.
  - Appendix C.3: "the number of hidden CoT tokens generated by o1 is scaling with the search space size", plotted on a log x-axis.
  - Against Z3 solver conflicts, o1 spends about 400 hidden tokens per conflict below 20 conflicts, and "this scaling pattern plateaus when Z3 conflicts exceed 30."
- **Relation to us:** The **closest pre-emption on token scaling**. Tokens growing with *log* search space, that is polynomially in puzzle size, is already visible here. It is also the best **method neighbour** for measuring instance hardness by solver effort. Two things are new in ours: the orthogonal depth knob s, and 96% accuracy where ZebraLogic's X-Large bucket collapses. We should compute a solver-side structural hardness per instance, such as search nodes for an exact solver with pruning, and relate tokens to it.

**`hazra2025have`**: Rishi Hazra, Gabriele Venturato, Pedro Zuidberg Dos Martires, Luc De Raedt (2025). *Have Large Language Models Learned to Reason? A Characterization via 3-SAT Phase Transition.* arXiv preprint (an updated version of `hazra2024can`, arXiv:2408.07215; a search snippet said COLM 2025, but the pages we fetched show no venue). https://arxiv.org/abs/2504.03930
[read: abstract pages of both versions; HTML full text v1 (queried, first ~100k characters)]
- **What it shows:** Varies the clause density of random 3-SAT (α) through the phase transition, which sits at about 4.26–4.27, to set typical-case hardness. LLM accuracy "drops to ≈10% in the hard region". DeepSeek R1 is the exception: its "accuracy in the hard region surpasses even the easy-region performance of LLMs." R1 "constructs and logically navigates a search tree" and backtracks when it hits conflicts. Its token counts "increase with α" and "remain high even in the Easy overconstrained region." The 2024 version had concluded that LLMs "are incapable of performing true reasoning" on 3-SAT.
- **Relation to us:** The key **method neighbour for typical-case hardness**, and a **contrast in mechanism**: R1 does in-context tree search on 3-SAT, while our model analyses the code statically. Our generator has no analogue of α yet. A density knob, such as the fraction of statements that couple functions through shared state or the rate of live branches, would let us look for a hardness peak.

**`yang2025nppc`**: Chang Yang, Ruiyu Wang, Junzhe Jiang, Qi Jiang, Qinggang Zhang, Yanchen Deng, Shuxin Li, Shuyue Hu, Bo Li, Florian T. Pokorny, Xiao Huang, Xinrun Wang (2025; v2 2026). *Nondeterministic Polynomial-time Problem Challenge: An Ever-Scaling Reasoning Benchmark for LLMs.* TMLR (arXiv comment: "Accepted to TMLR"). https://arxiv.org/abs/2504.11239
[read: abstract page; HTML full text v2 (queried, first ~100k of ~194k characters)]
- **What it shows:**
  - npgym generates instances of 25 NP-complete problems at any size, and the benchmark drives advanced LLMs below 10% accuracy. DeepSeek-R1, Claude-3.7-Sonnet and o1/o3-mini are strongest.
  - For Claude-3.7-Sonnet and R1, token counts "first … increase and then decrease" as instances get harder, which the authors read as reasoning failure.
  - On 3SAT, R1 uses roughly 10,000–20,000 tokens on successful solutions.
  - Error categories include "Manual Computation Errors and Complexity Avoidance" and "Reasoning Repetition".
- **Relation to us:** **Contrasts** with our continued, nearly 2^n-flat scaling, and is another **rise-then-fall precedent**. It scales one size knob per problem and does not separate description length from search space.

**`fan2024nphardeval`**: Lizhou Fan, Wenyue Hua, Lingyao Li, Haoyang Ling, Yongfeng Zhang (2024). *NPHardEval: Dynamic Benchmark on Reasoning Ability of Large Language Models via Complexity Classes.* ACL 2024 (Long Papers), pp. 4092–4114. https://aclanthology.org/2024.acl-long.225 (arXiv:2312.14890)
[read: arXiv abstract page; ACL Anthology page; HTML full text v4 (queried)]
- **What it shows:** 900 questions over 9 tasks in three classes:
  - P: sorted-array search, edit distance, shortest path.
  - NP-complete: TSP-decision, graph-colouring decision, knapsack.
  - NP-hard: TSP optimisation, graph-colouring optimisation, meeting scheduling.

  Each task has 10 difficulty levels, and the data are refreshed monthly. Average weighted accuracy was about 0.24 (P), 0.25 (NP-complete) and 0.02 (NP-hard), from models of early 2024; GPT-4 Turbo was strongest in most tasks.
- **Relation to us:** A **method neighbour** (procedural, refreshable instances, framed by complexity class) whose class-based framing we should **contrast**. Class membership is a worst-case label. Our 96% on an NP-hard family shows that typical instances from a given generator can be far easier.

**`dziri2023faith`**: Nouha Dziri, Ximing Lu, Melanie Sclar, Xiang Lorraine Li, Liwei Jiang, Bill Yuchen Lin, Sean Welleck, Peter West, Chandra Bhagavatula, Ronan Le Bras, Jena D. Hwang, Soumya Sanyal, Xiang Ren, Allyson Ettinger, Zaid Harchaoui, Yejin Choi (2023). *Faith and Fate: Limits of Transformers on Compositionality.* NeurIPS 2023 (Main Track). https://arxiv.org/abs/2305.18654
[read: arXiv abstract page; NeurIPS proceedings abstract page]
- **What it shows:** Casts multi-digit multiplication, logic grid puzzles and a dynamic-programming problem as computation graphs. Transformers tend to reduce multi-step reasoning to "linearized subgraph matching" rather than systematic procedures. Performance "can rapidly decay with increased task complexity", with a theoretical argument that errors compound in autoregressive generation.
- **Relation to us:** The **backdrop** for expecting errors to compound with n·s. Our 100%-accurate single-subset evaluation and 96% full-search accuracy show no such decay over our range in a 2026 reasoning model. Their graph depth and width vocabulary maps naturally onto our s and n.

**`valmeekam2024llms`** (with **`valmeekam2023planbench`**): Karthik Valmeekam, Kaya Stechly, Subbarao Kambhampati (2024). *LLMs Still Can't Plan; Can LRMs? A Preliminary Evaluation of OpenAI's o1 on PlanBench.* arXiv preprint. https://arxiv.org/abs/2409.13373. The benchmark is Valmeekam, Marquez, Olmo, Sreedharan, Kambhampati (2023), *PlanBench*, NeurIPS 2023 Datasets & Benchmarks, https://arxiv.org/abs/2206.10498.
[read: both abstract pages; HTML full text of 2409.13373 (queried)]
- **What it shows:**
  - o1-preview solves 97.8% (587/600) of Blocksworld instances zero-shot, but only 52.8% of the obfuscated Mystery Blocksworld.
  - On 110 larger problems (20–40-step plans), it falls to 23.63%, with most of its correct answers on plans under 28 steps.
  - Only 27% of unsolvable Blocksworld instances are flagged as impossible.
  - Cost is $42.12 per 100 instances for o1-preview.
- **Relation to us:** A **contrast**: planning accuracy in reasoning models degrades with plan length. Our answer length does not grow with search depth, which may be part of why we see no collapse. Mystery Blocksworld is a **method neighbour** for ruling out recall; our procedurally generated code serves the same purpose.

**`gandhi2025cognitive`**: Kanishk Gandhi, Ayush Chakravarthy, Anikait Singh, Nathan Lile, Noah D. Goodman (2025). *Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs.* arXiv preprint (a search summary says COLM 2025; the arXiv v2 page and HTML show no venue). https://arxiv.org/abs/2503.01307
[read: abstract page; HTML full text v2 (queried)]
- **What it shows:** Names four behaviours: verification, backtracking, subgoal setting and backward chaining. On Countdown under identical RL, Qwen-2.5-3B reaches about 60% and Llama-3.2-3B about 30%. Priming Llama with traces that contain these behaviours, even traces with wrong answers, lets it match Qwen.
- **Relation to us:** **Vocabulary for coding our traces.** The behaviour we observe most, eliminating dead branches and invariants by static reading, is none of the four; it is closest to subgoal setting or problem simplification. Coding a sample of our traces with their taxonomy would turn "static analysis, not enumeration" into a number.

**`tomlinson2026bapo`**: Kiran Tomlinson, Tobias Schnabel, Adith Swaminathan, Jennifer Neville (2026). *Reasoning about Reasoning: BAPO Bounds on Chain-of-Thought Token Complexity in LLMs.* ICML 2026 (per the arXiv comments field). https://arxiv.org/abs/2602.02909
[read: abstract page; HTML full text (queried, experiments section)]
- **What it shows:** In the bounded attention prefix oracle model, binary majority, triplet matching and graph reachability each need Ω(n) chain-of-thought tokens for input size n, with matching or near-matching constructions. GPT-5.2 is near-perfect at every reasoning level, with token use "approximately linear" in input size up to n = 101. Accuracy "quickly degrades to random chance" when reasoning is off or the budget is at its minimum. Gemini 2.5 Pro uses about 8,000–9,000 tokens at n = 101.
- **Relation to us:** **Supports** our reading. It gives a theory-backed reason to expect reasoning tokens to scale with the amount of input that must be read and cross-referenced. That is our "read-throughs" picture: tokens proportional to n·s. Their tasks are polynomial-time, so they say nothing about a 2^n search space.

**`laber2026scaling`**: Moritz Laber, Zohair Shafi, Germans Savcisens, Brennan Klein, Matteo Chinazzi, Samuel V. Scarpino, Albert-László Barabási, Alessandro Vespignani, Tina Eliassi-Rad (2026). *Scaling of Capability and Efficiency at Inference Time in Large Reasoning Models.* arXiv preprint. https://arxiv.org/abs/2609.27166
[read: abstract page; HTML full text v2 (queried, first ~100k of ~141k characters)]
- **What it shows:** Hierarchical Bayesian fits for the DeepSeek-R1-Distill family (1.5B–70B) on addition, brackets, parity and index tasks. Accuracy decays roughly exponentially with instance size n; the decay scale grows from about 26 (1.5B) to about 364 (70B) on addition. Output length follows a power law in n, with exponents of about 0.52–0.57 on the index task, and the power-law parameters show no systematic dependence on model size.
- **Relation to us:** A **method neighbour** for our log-log token regression, with a more careful Bayesian treatment we could borrow. Its tasks are polynomial-time and its models are distills, so it is not a pre-emption.

**`berdoz2026reasoning`**: Frédéric Berdoz, Luca A. Lanzendörfer, Fabian Farestam, Roger Wattenhofer (2026). *Reasoning Structure of Large Language Models.* ICML 2026 (per the arXiv comments field). https://arxiv.org/abs/2606.03883
[read: abstract page; HTML full text (queried, first ~100k of ~152k characters)]
- **What it shows:**
  - The benchmark has 21 deterministic grid puzzles at four difficulty levels. Traces are converted into claim-dependency graphs, and an efficiency metric η is defined on them.
  - GPT-5 falls from 83.8% (Trivial) to 5.7% (Human hard) as its tokens rise from about 4.2k to 19.9k.
  - Token count barely correlates with η (r = −0.05) but does correlate with verification overhead (r = 0.53). The authors' reading: extra tokens mostly go to checking.
  - "The hardest regime remains largely unsolved for all models."
- **Relation to us:** A **method neighbour** for trace analysis. Our "static analysis, not enumeration" claim is qualitative; their pipeline is one way to quantify how much of our token budget is solution-building, verification or exploration.

**`jiang2026nlco`**: Xia Jiang, Jing Chen, Cong Zhang, Jie Gao, Chengpeng Hu, Chenhao Zhang, Yaoxin Wu, Yingqian Zhang (2026). *Reasoning in a Combinatorial and Constrained World: Benchmarking LLMs on Natural-Language Combinatorial Optimization.* Findings of ACL 2026, pp. 30592–30648. https://aclanthology.org/2026.findings-acl.1529/ (arXiv:2602.02188)
[read: arXiv abstract page; ACL Anthology page]
- **What it shows:** NLCO has 43 combinatorial-optimisation problems stated in natural language; models must output a solution directly, without code or solvers. Problems are organised by a four-layer taxonomy of variables, constraints, global patterns and objectives. Strong models do well on small instances, but feasibility and quality degrade as instances grow, even as the models spend more reasoning tokens. Set-based tasks are relatively easy; graph-structured problems and bottleneck objectives fail more often.
- **Relation to us:** The **closest neighbour in task type**: tool-free subset selection. "Set-based tasks are relatively easy" agrees with our high accuracy. Their degradation with size is a **contrast** we should engage with, since their instances may not be white-box code that rewards static reading.

### Secondary (verified; shorter notes)

- **`heyman2025evaluating`**: Alex Heyman, Joel Zylberberg (2025). *Evaluating the Systematic Reasoning Abilities of Large Language Models through Graph Coloring.* arXiv preprint. https://arxiv.org/abs/2502.07087 [read: abstract page]. k-colouring with 2–4 colours and 4–8 vertices, difficulty ranked with partial solvers. Every model except o1-mini and DeepSeek-R1 had error rates above 60% on difficult problem types; o1-mini stayed above 15% and R1 above 10%. No model was perfect, even on 2-colouring 4-vertex graphs. Relation: **contrast**. Errors persist on tiny instances, whereas our errors cluster only in the largest and deepest cells.
- **`utsho2026empirical`**: Md. Fahad Ullah Utsho, Mohd. Ruhul Ameen, Akif Islam, Md. Golam Rashed, Dipankar Das (2026). *Empirical Evidence of Complexity-Induced Limits in Large Language Models on Finite Discrete State-Space Problems with Explicit Validity Constraints.* arXiv preprint. https://arxiv.org/abs/2604.13371 [read: abstract page]. Nine tasks: SAT, cryptarithmetic, graph colouring, River Crossing, Tower of Hanoi, Water Jug, Checker Jumping, Sudoku and Rubik's Cube. Accuracy drops abruptly past task-specific thresholds ("reasoning collapse"), often by more than 50%, and longer reasoning does not reliably improve correctness. Relation: a 2026 **replication of the collapse pattern**, another reason we must push n and s until we find, or rule out, our threshold.
- **`sinha2026illusion`**: Akshit Sinha, Arvindh Arun, Shashwat Goel, Steffen Staab, Jonas Geiping (2026). *The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs.* ICLR 2026. https://arxiv.org/abs/2509.09677 [read: abstract page]. Isolates execution by giving the plan and the knowledge. Per-step accuracy falls with the number of steps, partly through "self-conditioning" on the model's own earlier errors. Thinking mitigates this; scale does not. Relation: **supports** our separate single-subset execution check, which runs at 100% with linear cost. Execution errors are the failure mode to rule out before calling a search failure a search failure.
- **`pang2026not`**: Ziqi Pang, Yu-Xiong Wang (2026). *Not All Reasoning Generalizes: A Case Study on Learning Generalizable Reasoning Strategies in RLVR.* arXiv preprint. https://arxiv.org/abs/2611.03627 [read: abstract page]. On inverse-function tasks, an RLVR-trained model uses structured derivation in distribution but falls back to brute-force enumeration under out-of-distribution shifts, and its accuracy drops. Relation: a **conceptual neighbour** for our derivation-not-enumeration observation. It also suggests a test: whether our model switches to enumeration on the largest or least structured instances.
- **`balachandran2025inference`**: Vidhisha Balachandran, Jingya Chen, Lingjiao Chen, Shivam Garg, Neel Joshi, Yash Lara, John Langford, Besmira Nushi, Vibhav Vineet, Yue Wu, Safoora Yousefi (2025). *Inference-Time Scaling for Complex Tasks: Where We Stand and What Lies Ahead.* arXiv preprint. https://arxiv.org/abs/2504.00294 [read: abstract page]. Nine models on eight task families, including NP-hard problems. The benefits of inference-time scaling shrink as complexity grows, and "simply using more tokens does not necessarily translate to higher accuracy" in the hardest regimes. Relation: **contrast** at the hard end; our extra tokens track code size and buy accuracy.
- **`marjanovic2025thoughtology`**: Sara Vera Marjanović, Arkil Patel, Vaibhav Adlakha, Milad Aghajohari, Parishad BehnamGhader, Mehar Bhatia, Aditi Khandelwal, Austin Kraft, Benno Krojer, Xing Han Lù, Nicholas Meade, Dongchan Shin, Amirhossein Kazemnejad, Gaurav Kamath, Marius Mosbach, Karolina Stańczak, Siva Reddy (2025). *DeepSeek-R1 Thoughtology: Let's think about LLM Reasoning.* TMLR (per the arXiv comments field; the year of TMLR publication was not confirmed, so the BibTeX entry uses the 2025 arXiv year). https://arxiv.org/abs/2504.07128 [read: abstract page]. A taxonomy of R1's reasoning building blocks. It reports a "sweet spot" beyond which extra inference time hurts, and "rumination" over problem formulations already explored. Relation: **vocabulary** for trace coding, and a caution that more tokens is not always better.
- **`gema2025inverse`**: Aryo Pradipta Gema, Alexander Hägele, Runjin Chen, Andy Arditi, Jacob Goldman-Wetzler, Kit Fraser-Taliente, Henry Sleight, Linda Petrini, Julian Michael, Beatrice Alex, Pasquale Minervini, Yanda Chen, Joe Benton, Ethan Perez (2025). *Inverse Scaling in Test-Time Compute.* TMLR (12/2025). https://arxiv.org/abs/2507.14417 [read: abstract page]. Builds tasks, including deduction with constraint tracking, where longer reasoning lowers accuracy, and lists five failure modes. Relation: **contrast**. In our setting longer reasoning tracks the size of the program and does not visibly hurt, but our tasks contain no distractors.

### Pre-emption and contradiction risk, stated plainly

1. **Polynomial, not exponential, token growth on combinatorial tasks is already reported**: ZebraLogic (tokens against log search space; about 400 tokens per Z3 conflict), Estermann & Wattenhofer (linear in grid cells), Laber et al. (power law in instance size) and Tomlinson et al. (Ω(n) bound, about linear in practice). Our claim has to be the *decoupling*: code depth s against search-space size 2^n as orthogonal knobs, depth dominating, and calibration in single-evaluation units. We found no paper that does this.
2. **Rise-then-fall effort** (Shojaee et al.; NPPC; o3-mini in Estermann & Wattenhofer) contradicts our monotone scaling, unless we are below the critical complexity. The n = 16–24 runs are the test; until then we should not claim that effort never declines.
3. **"The instances are easy"** is the reviewer attack these papers invite. NPHardEval-style worst-case labels mean little without a typical-case hardness measure; Hazra et al.'s α and ZebraLogic's Z3 conflicts are the models to follow. Our additive-variance analysis helps but should be paired with a solver-effort measure.
4. **Mechanism:** R1's tree search with backtracking on 3-SAT (Hazra et al.) and "RL-tuned searchers" (Varela et al.) contrast with our static-analysis traces. This is a finding for us, not a threat, but it needs quantitative trace coding (Gandhi et al. taxonomy, or Berdoz et al. graphs) to stand up.
5. We found no paper in this set that tests a sequential-greedy heuristic against LLM errors on NP-hard selection, or that measures how far instances depart from additivity. Both appear to be ours, within the limits of this search.

---

## 3. BibTeX

```bibtex
@inproceedings{shojaee2025illusion,
  title     = {The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity},
  author    = {Shojaee, Parshin and Mirzadeh, Iman and Alizadeh, Keivan and Horton, Maxwell and Bengio, Samy and Farajtabar, Mehrdad},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  eprint    = {2506.06941},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2506.06941}
}

@misc{lawsen2025illusion,
  title     = {The Illusion of the Illusion of Thinking},
  author    = {Lawsen, A.},
  year      = {2025},
  eprint    = {2506.09250},
  archivePrefix = {arXiv},
  note      = {Comment on arXiv:2506.06941},
  url       = {https://arxiv.org/abs/2506.09250}
}

@misc{varela2025rethinking,
  title     = {Rethinking the Illusion of Thinking},
  author    = {Dellibarda Varela, I{\~n}aki and Romero-Sorozabal, Pablo and Rocon, Eduardo and Cebrian, Manuel},
  year      = {2025},
  eprint    = {2507.01231},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2507.01231}
}

@inproceedings{estermann2025reasoning,
  title     = {Reasoning Effort and Problem Complexity: A Scaling Analysis in {LLMs}},
  author    = {Estermann, Benjamin and Wattenhofer, Roger},
  booktitle = {ICLR 2025 Workshop on Reasoning and Planning for Large Language Models},
  year      = {2025},
  eprint    = {2503.15113},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2503.15113}
}

@inproceedings{lin2025zebralogic,
  title     = {{ZebraLogic}: On the Scaling Limits of {LLMs} for Logical Reasoning},
  author    = {Lin, Bill Yuchen and Le Bras, Ronan and Richardson, Kyle and Sabharwal, Ashish and Poovendran, Radha and Clark, Peter and Choi, Yejin},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year      = {2025},
  eprint    = {2502.01100},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.01100}
}

@misc{hazra2025have,
  title     = {Have Large Language Models Learned to Reason? A Characterization via 3-{SAT} Phase Transition},
  author    = {Hazra, Rishi and Venturato, Gabriele and Zuidberg Dos Martires, Pedro and De Raedt, Luc},
  year      = {2025},
  eprint    = {2504.03930},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2504.03930}
}

@misc{hazra2024can,
  title     = {Can Large Language Models Reason? A Characterization via 3-{SAT}},
  author    = {Hazra, Rishi and Venturato, Gabriele and Zuidberg Dos Martires, Pedro and De Raedt, Luc},
  year      = {2024},
  eprint    = {2408.07215},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2408.07215}
}

@article{yang2025nppc,
  title     = {Nondeterministic Polynomial-time Problem Challenge: An Ever-Scaling Reasoning Benchmark for {LLMs}},
  author    = {Yang, Chang and Wang, Ruiyu and Jiang, Junzhe and Jiang, Qi and Zhang, Qinggang and Deng, Yanchen and Li, Shuxin and Hu, Shuyue and Li, Bo and Pokorny, Florian T. and Huang, Xiao and Wang, Xinrun},
  journal   = {Transactions on Machine Learning Research},
  year      = {2026},
  note      = {arXiv:2504.11239 (v1 2025); accepted to TMLR},
  url       = {https://arxiv.org/abs/2504.11239}
}

@inproceedings{fan2024nphardeval,
  title     = {{NPHardEval}: Dynamic Benchmark on Reasoning Ability of Large Language Models via Complexity Classes},
  author    = {Fan, Lizhou and Hua, Wenyue and Li, Lingyao and Ling, Haoyang and Zhang, Yongfeng},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {4092--4114},
  year      = {2024},
  address   = {Bangkok, Thailand},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2024.acl-long.225},
  url       = {https://aclanthology.org/2024.acl-long.225}
}

@inproceedings{dziri2023faith,
  title     = {Faith and Fate: Limits of Transformers on Compositionality},
  author    = {Dziri, Nouha and Lu, Ximing and Sclar, Melanie and Li, Xiang Lorraine and Jiang, Liwei and Lin, Bill Yuchen and Welleck, Sean and West, Peter and Bhagavatula, Chandra and Le Bras, Ronan and Hwang, Jena D. and Sanyal, Soumya and Ren, Xiang and Ettinger, Allyson and Harchaoui, Zaid and Choi, Yejin},
  booktitle = {Advances in Neural Information Processing Systems 36 (NeurIPS)},
  year      = {2023},
  eprint    = {2305.18654},
  archivePrefix = {arXiv},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2023/hash/deb3c28192f979302c157cb653c15e90-Abstract.html}
}

@misc{valmeekam2024llms,
  title     = {{LLMs} Still Can't Plan; Can {LRMs}? A Preliminary Evaluation of {OpenAI}'s o1 on {PlanBench}},
  author    = {Valmeekam, Karthik and Stechly, Kaya and Kambhampati, Subbarao},
  year      = {2024},
  eprint    = {2409.13373},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2409.13373}
}

@inproceedings{valmeekam2023planbench,
  title     = {{PlanBench}: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change},
  author    = {Valmeekam, Karthik and Marquez, Matthew and Olmo, Alberto and Sreedharan, Sarath and Kambhampati, Subbarao},
  booktitle = {Advances in Neural Information Processing Systems 36 (NeurIPS), Datasets and Benchmarks Track},
  year      = {2023},
  eprint    = {2206.10498},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2206.10498}
}

@misc{gandhi2025cognitive,
  title     = {Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective {STaRs}},
  author    = {Gandhi, Kanishk and Chakravarthy, Ayush and Singh, Anikait and Lile, Nathan and Goodman, Noah D.},
  year      = {2025},
  eprint    = {2503.01307},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2503.01307}
}

@inproceedings{tomlinson2026bapo,
  title     = {Reasoning about Reasoning: {BAPO} Bounds on Chain-of-Thought Token Complexity in {LLMs}},
  author    = {Tomlinson, Kiran and Schnabel, Tobias and Swaminathan, Adith and Neville, Jennifer},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2602.02909},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2602.02909}
}

@misc{laber2026scaling,
  title     = {Scaling of Capability and Efficiency at Inference Time in Large Reasoning Models},
  author    = {Laber, Moritz and Shafi, Zohair and Savcisens, Germans and Klein, Brennan and Chinazzi, Matteo and Scarpino, Samuel V. and Barab{\'a}si, Albert-L{\'a}szl{\'o} and Vespignani, Alessandro and Eliassi-Rad, Tina},
  year      = {2026},
  eprint    = {2609.27166},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2609.27166}
}

@inproceedings{berdoz2026reasoning,
  title     = {Reasoning Structure of Large Language Models},
  author    = {Berdoz, Fr{\'e}d{\'e}ric and Lanzend{\"o}rfer, Luca A. and Farestam, Fabian and Wattenhofer, Roger},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2606.03883},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2606.03883}
}

@inproceedings{jiang2026nlco,
  title     = {Reasoning in a Combinatorial and Constrained World: Benchmarking {LLMs} on Natural-Language Combinatorial Optimization},
  author    = {Jiang, Xia and Chen, Jing and Zhang, Cong and Gao, Jie and Hu, Chengpeng and Zhang, Chenhao and Wu, Yaoxin and Zhang, Yingqian},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  pages     = {30592--30648},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
  eprint    = {2602.02188},
  archivePrefix = {arXiv},
  url       = {https://aclanthology.org/2026.findings-acl.1529/}
}

@misc{heyman2025evaluating,
  title     = {Evaluating the Systematic Reasoning Abilities of Large Language Models through Graph Coloring},
  author    = {Heyman, Alex and Zylberberg, Joel},
  year      = {2025},
  eprint    = {2502.07087},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.07087}
}

@misc{utsho2026empirical,
  title     = {Empirical Evidence of Complexity-Induced Limits in Large Language Models on Finite Discrete State-Space Problems with Explicit Validity Constraints},
  author    = {Utsho, Md. Fahad Ullah and Ameen, Mohd. Ruhul and Islam, Akif and Rashed, Md. Golam and Das, Dipankar},
  year      = {2026},
  eprint    = {2604.13371},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2604.13371}
}

@inproceedings{sinha2026illusion,
  title     = {The Illusion of Diminishing Returns: Measuring Long Horizon Execution in {LLMs}},
  author    = {Sinha, Akshit and Arun, Arvindh and Goel, Shashwat and Staab, Steffen and Geiping, Jonas},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2509.09677},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2509.09677}
}

@misc{pang2026not,
  title     = {Not All Reasoning Generalizes: A Case Study on Learning Generalizable Reasoning Strategies in {RLVR}},
  author    = {Pang, Ziqi and Wang, Yu-Xiong},
  year      = {2026},
  eprint    = {2611.03627},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2611.03627}
}

@misc{balachandran2025inference,
  title     = {Inference-Time Scaling for Complex Tasks: Where We Stand and What Lies Ahead},
  author    = {Balachandran, Vidhisha and Chen, Jingya and Chen, Lingjiao and Garg, Shivam and Joshi, Neel and Lara, Yash and Langford, John and Nushi, Besmira and Vineet, Vibhav and Wu, Yue and Yousefi, Safoora},
  year      = {2025},
  eprint    = {2504.00294},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2504.00294}
}

@article{marjanovic2025thoughtology,
  title     = {{DeepSeek-R1} Thoughtology: Let's think about {LLM} Reasoning},
  author    = {Marjanovi{\'c}, Sara Vera and Patel, Arkil and Adlakha, Vaibhav and Aghajohari, Milad and BehnamGhader, Parishad and Bhatia, Mehar and Khandelwal, Aditi and Kraft, Austin and Krojer, Benno and L{\`u}, Xing Han and Meade, Nicholas and Shin, Dongchan and Kazemnejad, Amirhossein and Kamath, Gaurav and Mosbach, Marius and Sta{\'n}czak, Karolina and Reddy, Siva},
  journal   = {Transactions on Machine Learning Research},
  year      = {2025},
  eprint    = {2504.07128},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2504.07128}
}

@article{gema2025inverse,
  title     = {Inverse Scaling in Test-Time Compute},
  author    = {Gema, Aryo Pradipta and H{\"a}gele, Alexander and Chen, Runjin and Arditi, Andy and Goldman-Wetzler, Jacob and Fraser-Taliente, Kit and Sleight, Henry and Petrini, Linda and Michael, Julian and Alex, Beatrice and Minervini, Pasquale and Chen, Yanda and Benton, Joe and Perez, Ethan},
  journal   = {Transactions on Machine Learning Research},
  year      = {2025},
  eprint    = {2507.14417},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2507.14417}
}
```
