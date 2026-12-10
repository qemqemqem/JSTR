# Verified Bibliography: Joint Selection Theory of Reasoning (JSTR) & Resource-Bounded CoT-RASP

This bibliography compiles **39 web-verified references** organized into 7 thematic clusters supporting our theoretical and empirical paper on the **Joint Selection Theory of Reasoning (JSTR)** formalized via **Resource-Bounded CoT-RASP**, evaluated across four model organisms: (1) **Match-$k$ / Game of Set**, (2) **backtrack-stratified Zebra puzzles**, (3) **$S_5$ sequential-depth state tracking**, and (4) **Autobattler / Frustrated Hypergraph / Dinner Party** selection tasks.

Every author list, title, venue, year, arXiv identifier, and DOI below has been verified via web search. A complete BibTeX block appears at the bottom of this file.

---

## 1. RASP, RASP-L, C-RASP, CoT-RASP, and Transformer Circuit Expressivity

1. **`weiss2021thinking`** — Gail Weiss, Yoav Goldberg, and Eran Yahav (2021). *Thinking Like Transformers*. In *Proceedings of the 38th International Conference on Machine Learning (ICML 2021)*. [arXiv:2106.06981](https://arxiv.org/abs/2106.06981)
   - **JSTR / CoT-RASP relevance:** Introduces the original RASP programming language modeling transformer-encoder computations via selectors and elementwise aggregates, linking program structure to layer and head counts. Our Resource-Bounded CoT-RASP builds directly on this abstraction while incorporating autoregressive CoT token budgets, state-width constraints, and joint-selection arity bottlenecks.

2. **`zhou2024algorithms`** — Hattie Zhou, Arwen Bradley, Etai Littwin, Noam Razin, Omid Saremi, Josh Susskind, Samy Bengio, and Preetum Nakkiran (2024). *What Algorithms Can Transformers Learn? A Study in Length Generalization*. In *International Conference on Learning Representations (ICLR 2024)*. [arXiv:2310.16028](https://arxiv.org/abs/2310.16028)
   - **JSTR / CoT-RASP relevance:** Formulates the RASP-L / RASP-Generalization Conjecture—that transformers length-generalize when a task admits a short length-independent RASP program—and shows how scratchpad design governs learnability. We extend this lens from unary/sequential algorithmic tasks to multi-element joint selection, explaining why high-arity selection requires explicit CoT decomposition to stay within learnable program complexity.

3. **`yang2024counting`** — Andy Yang and David Chiang (2024). *Counting Like Transformers: Compiling Temporal Counting Logic Into Softmax Transformers*. In *Conference on Language Models (COLM 2024)*. [arXiv:2404.04393](https://arxiv.org/abs/2404.04393)
   - **JSTR / CoT-RASP relevance:** Introduces C-RASP and proves its formal equivalence to temporal counting logic $\mathsf{K}_t[\#]$, establishing a tight compilation lower bound for future-masked softmax transformers without positional encodings. This provides the exact softmax-faithful formal foundation that our Resource-Bounded CoT-RASP extends with bounded scratchpad steps and selection-width accounting.

4. **`jiang2025softmax`** — Hongjian Jiang, Michael Hahn, Georg Zetzsche, and Anthony Widjaja Lin (2025). *Softmax Transformers are Turing-Complete*. Preprint, November 2025. [arXiv:2511.20038](https://arxiv.org/abs/2511.20038)
   - **JSTR / CoT-RASP relevance:** Proves that length-generalizable softmax CoT transformers are Turing-complete by introducing CoT C-RASP (with causal masking and relative positional encodings). Whereas Jiang et al. establish asymptotic Turing universality with unbounded CoT, our paper complements this with *resource-bounded* CoT-RASP separations showing sharp finite-budget failure cliffs across joint-selection arity, backtracking depth, and serial state depth.

5. **`merrill2023parallelism`** — William Merrill and Ashish Sabharwal (2023). *The Parallelism Tradeoff: Limitations of Log-Precision Transformers*. *Transactions of the Association for Computational Linguistics (TACL)*, 2023. [arXiv:2207.00729](https://arxiv.org/abs/2207.00729)
   - **JSTR / CoT-RASP relevance:** Proves that constant-depth log-precision transformers lie inside $\mathsf{TC}^0$, formalizing the tradeoff between parallelizability and inherently sequential computation. This anchors our baseline separation between single-pass parallel attention and sequential CoT execution on $S_5$ state tracking and multi-step CSP propagation.

6. **`merrill2024expressive`** — William Merrill and Ashish Sabharwal (2024). *The Expressive Power of Transformers with Chain of Thought*. In *International Conference on Learning Representations (ICLR 2024)*. [arXiv:2310.07923](https://arxiv.org/abs/2310.07923)
   - **JSTR / CoT-RASP relevance:** Characterizes how CoT length scales transformer expressivity across $\log n$ ($\subseteq \mathsf{L}$), linear (all regular languages), and polynomial ($\mathsf{P}$) token budgets. Our work refines this asymptotic hierarchy by analyzing concrete finite-resource regimes (width, depth, and CoT steps) across both serial ($S_5$) and combinatorial joint-selection (Match-$k$, Zebra, Frustrated Hypergraph) tasks.

7. **`merrill2024illusion`** — William Merrill, Jackson Petty, and Ashish Sabharwal (2024). *The Illusion of State in State-Space Models*. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. [arXiv:2404.08819](https://arxiv.org/abs/2404.08819)
   - **JSTR / CoT-RASP relevance:** Demonstrates that standard linear SSMs share the $\mathsf{TC}^0$ ceiling of transformers and fail on non-solvable group word problems such as $S_5$ permutation composition. Directly motivates our $S_5$ sequential-depth model organism as the canonical serial-depth control contrasting against parallelizable joint-selection bottlenecks.

8. **`sanford2023representational`** — Clayton Sanford, Daniel J. Hsu, and Matus Telgarsky (2023). *Representational Strengths and Limitations of Transformers*. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. [arXiv:2306.02896](https://arxiv.org/abs/2306.02896)
   - **JSTR / CoT-RASP relevance:** Uses communication complexity to prove that single-layer attention solves sparse averaging in $O(\log n)$ width while suffering an $\Omega(n)$ bottleneck on triple detection ($\mathsf{Match3}$). This directly grounds our Match-$k$ / Game of Set model organism, where JSTR generalizes pairwise-vs-higher-order interaction limits to $k$-ary joint selection under bounded CoT.

9. **`sanford2024transformers`** — Clayton Sanford, Daniel Hsu, and Matus Telgarsky (2024). *Transformers, Parallel Computation, and Logarithmic Depth*. In *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*. [arXiv:2402.09268](https://arxiv.org/abs/2402.09268)
   - **JSTR / CoT-RASP relevance:** Establishes formal equivalence between constant-depth self-attention and Massively Parallel Computation (MPC) rounds, clarifying what logarithmic-depth transformers can compute in parallel. Helps delineate which sub-problems in our four organisms yield to parallel depth (e.g., shallow propagation) versus requiring explicit sequential CoT or search.

10. **`li2024chain`** — Zhiyuan Li, Hong Liu, Denny Zhou, and Tengyu Ma (2024). *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*. In *International Conference on Learning Representations (ICLR 2024)*. [arXiv:2402.12875](https://arxiv.org/abs/2402.12875)
    - **JSTR / CoT-RASP relevance:** Proves that constant-bit-precision constant-depth transformers lie in $\mathsf{AC}^0$ without CoT, whereas $T$ steps of CoT simulate arbitrary size-$T$ Boolean circuits, with empirical validation on permutation composition and circuit value problems. Supports our $S_5$ sequential-depth analysis while highlighting the contrast with JSTR's combinatorial search and joint-selection failures even when $T$ is generous.

11. **`feng2023towards`** — Guhao Feng, Bohang Zhang, Yun-Tian Gu, Haotian Ye, Di He, and Liwei Wang (2023). *Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective*. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023, Oral)*. [arXiv:2305.15408](https://arxiv.org/abs/2305.15408)
    - **JSTR / CoT-RASP relevance:** Proves circuit-complexity impossibility results for direct-answer bounded-depth transformers on arithmetic and linear equations, and constructs constant-size CoT transformers for dynamic programming. Contrasts sharply with our Frustrated Hypergraph / Autobattler organism, where the absence of optimal substructure prevents simple DP-style CoT decompositions.

12. **`liu2023transformers`** — Bingbin Liu, Jordan T. Ash, Surbhi Goel, Akshay Krishnamurthy, and Cyril Zhang (2023). *Transformers Learn Shortcuts to Automata*. In *International Conference on Learning Representations (ICLR 2023, Oral)*. [arXiv:2210.10749](https://arxiv.org/abs/2210.10749)
    - **JSTR / CoT-RASP relevance:** Uses Krohn-Rhodes algebraic automata theory to show that transformers find $O(1)$-depth shortcuts for solvable automata and $O(\log T)$-depth shortcuts for general finite automata, explaining both in-distribution success and OOD brittleness. Directly motivates choosing non-solvable $S_5$ (no $O(1)$ shortcut) as our sequential-depth organism to isolate genuine serial state tracking from parallel shortcuts.

13. **`xu2026cot`** — Kevin Xu and Issei Sato (2026). *To CoT or To Loop? A Formal Comparison Between Chain-of-Thought and Looped Transformers* (published as *A Formal Comparison Between Chain of Thought and Latent Thought*). In *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*. [arXiv:2505.19245](https://arxiv.org/abs/2505.19245) (updated version: [arXiv:2509.25239](https://arxiv.org/abs/2509.25239))
    - **JSTR / CoT-RASP relevance:** Formally separates looped transformers (latent recursion scaling with DAG depth for deterministic parallel evaluation) from stochastic CoT (scaling with computation-graph size for self-reducible problems like SAT). Directly informs our architectural discussion of why latent looping helps deterministic propagation (shallow Zebra / $S_5$ depth) whereas explicit discrete commitment is critical for branching joint selection.

14. **`nie2025llada`** — Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li (2025). *Large Language Diffusion Models* (LLaDA). In *Advances in Neural Information Processing Systems 38 (NeurIPS 2025, Oral)*. [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
    - **JSTR / CoT-RASP relevance:** Establishes scalable masked discrete diffusion LLMs with bidirectional attention and parallel iterative denoising as a viable non-autoregressive alternative to left-to-right transformers. Provides the canonical parallel-decoding architecture against which JSTR compares left-to-right greedy commitment versus iterative global refinement.

15. **`ni2026flexibility`** — Zanlin Ni, Shenzhi Wang, Yang Yue, Tianyu Yu, Weilin Zhao, Yeguo Hua, Tianyi Chen, Jun Song, Cheng Yu, Bo Zheng, and Gao Huang (2026). *The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models*. In *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026, Outstanding Paper)*. [arXiv:2601.15165](https://arxiv.org/abs/2601.15165)
    - **JSTR / CoT-RASP relevance:** Discovers that arbitrary-order decoding in discrete diffusion LLMs harms reasoning because models bypass high-uncertainty logical "fork" tokens, causing premature solution-space collapse, and shows that autoregressive-order RL (`JustGRPO`) restores reasoning while retaining parallel decoding. Strongly corroborates JSTR's prediction that evading joint commitment at branching points degrades combinatorial search.

---

## 2. Zebra Puzzles, CSPs, and Scaling Cliffs

16. **`lin2025zebralogic`** — Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, and Yejin Choi (2025). *ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning*. In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*. [arXiv:2502.01100](https://arxiv.org/abs/2502.01100)
    - **JSTR / CoT-RASP relevance:** Introduces the ZebraLogic CSP benchmark and documents a sharp "curse of complexity" scaling cliff in frontier LLMs and reasoning models (o1, DeepSeek-R1) as search-space size grows. Our backtrack-stratified Zebra organism builds directly on ZebraLogic by disentangling pure search-space size from *backtrack depth* (constraint propagation vs. joint disjunctive branching), explaining the mechanism behind the cliff via JSTR.

17. **`tyagi2024step`** — Nemika Tyagi, Mihir Parmar, Mohith Kulkarni, Aswin RRV, Nisarg Patel, Mutsumi Nakamura, Arindam Mitra, and Chitta Baral (2024). *Step-by-Step Reasoning to Solve Grid Puzzles: Where do LLMs Falter?*. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024)*. [arXiv:2407.14790](https://arxiv.org/abs/2407.14790)
    - **JSTR / CoT-RASP relevance:** Introduces the GridPuzzle dataset (274 logic grid puzzles) and `PuzzleEval` with a fine-grained error taxonomy showing that LLMs make localized premise- and deduction-level errors in intermediate steps even under advanced prompting. Complements our Zebra organism by showing empirically *where* stepwise CoT breaks down when models must coordinate multiple interacting grid constraints.

18. **`bruun2025multizebralogic`** — Sofie Helene Bruun and Dan Saattrup Smart (2025). *MultiZebraLogic: A Multilingual Logical Reasoning Benchmark*. Preprint, November 2025. [arXiv:2511.03553](https://arxiv.org/abs/2511.03553)
    - **JSTR / CoT-RASP relevance:** Extends Zebra puzzles across nine Germanic languages and introduces irrelevant "red herring" clues, showing that puzzle dimensions and distractor clues—rather than language or surface theme—drive accuracy drops. Supports our claim that Zebra scaling cliffs reflect structural CSP / joint-selection complexity rather than linguistic or surface-template artifacts.

19. **`shojaee2025illusion`** — Parshin Shojaee, Iman Mirzadeh, Keivan Alizadeh, Maxwell Horton, Samy Bengio, and Mehrdad Farajtabar (2025). *The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity*. Preprint, June 2025. [arXiv:2506.06941](https://arxiv.org/abs/2506.06941)
    - **JSTR / CoT-RASP relevance:** Uses controllable puzzle environments (e.g., Tower of Hanoi, River Crossing) to identify three complexity regimes where Large Reasoning Models suffer complete accuracy collapse and even reduce thinking effort past a threshold. Our paper engages critically with this phenomenon: by controlling for output-length/solvability confounds and stratifying our four organisms by exact theoretical axes (arity $k$, backtrack depth, $S_5$ depth, frustration), we separate genuine computational/selection cliffs from token-budget artifacts.

---

## 3. Game of Set, Match-$k$, and Cap Sets

20. **`wu2024reasoning`** — Zhaofeng Wu, Linlu Qiu, Alexis Ross, Ekin Akyürek, Boyuan Chen, Bailin Wang, Najoung Kim, Jacob Andreas, and Yoon Kim (2024). *Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks*. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL 2024)*. [arXiv:2307.02477](https://arxiv.org/abs/2307.02477)
    - **JSTR / CoT-RASP relevance:** Demonstrates sharp LLM performance drops on counterfactual variants of familiar algorithmic and reasoning tasks, distinguishing genuine computation from memorized recitation. Motivates using procedurally generated, low-memorization relational-combinatorial tasks (Match-$k$ / Game of Set and randomized Autobattler hypergraphs) to isolate true joint-selection capacity.

21. **`altabaa2024abstractors`** — Awni Altabaa, Taylor Webb, Jonathan D. Cohen, and John Lafferty (2024). *Abstractors and Relational Cross-Attention: An Inductive Bias for Explicit Relational Reasoning in Transformers*. In *International Conference on Learning Representations (ICLR 2024)*. [arXiv:2304.00195](https://arxiv.org/abs/2304.00195)
    - **JSTR / CoT-RASP relevance:** Proposes the "relational bottleneck" and Abstractor module via relational cross-attention to disentangle object features from pairwise relations, dramatically improving relational generalization. Contrasts cleanly with our Match-$k$ / Set organism: even when pairwise relations are cleanly represented, $k \ge 3$ joint selection (finding collinear triples in $\mathbb{F}_3^d$) requires higher-order multi-way coordination beyond pairwise dot products.

22. **`romeraparedes2024funsearch`** — Bernardino Romera-Paredes, Mohammadamin Barekatain, Alexander Novikov, Matej Balog, M. Pawan Kumar, Emilien Dupont, Francisco J. R. Ruiz, Jordan S. Ellenberg, Pengming Wang, Omar Fawzi, Pushmeet Kohli, and Alhussein Fawzi (2024). *Mathematical discoveries from program search with large language models*. *Nature*, 2024. DOI: [10.1038/s41586-023-06924-6](https://doi.org/10.1038/s41586-023-06924-6)
    - **JSTR / CoT-RASP relevance:** Uses evolutionary LLM-guided program search (`FunSearch`) coupled with an exact evaluator to discover record-breaking constructions for the cap set problem (maximal Set-free subsets of $\mathbb{F}_3^n$). Illustrates our central thesis in practice: LLMs struggle to select large Set-free structures directly, but succeed when embedded in externalized search with exact verification over compact priority functions.

23. **`ellenberg2017large`** — Jordan S. Ellenberg and Dion Gijswijt (2017). *On large subsets of $\mathbb{F}_q^n$ with no three-term arithmetic progression*. *Annals of Mathematics*, 185(1):339–343, 2017. DOI: [10.4007/annals.2017.185.1.8](https://doi.org/10.4007/annals.2017.185.1.8)
    - **JSTR / CoT-RASP relevance:** Establishes the exponential upper bound on cap sets in $\mathbb{F}_3^n$ (sets containing no three-term arithmetic progressions, i.e., no valid Game of Set triples). Provides the mathematical foundation for constructing hard negative/decoy boards and calibrated density regimes in our Game of Set / Match-$k$ model organism.

---

## 4. Cognitive Theories of Reasoning (ETR & Mental Models)

24. **`koralus2013erotetic`** — Philipp Koralus and Salvador Mascarenhas (2013). *The Erotetic Theory of Reasoning: Bridges between Formal Semantics and the Psychology of Deductive Inference*. *Philosophical Perspectives*, 27(1):312–365, 2013. DOI: [10.1111/phpe.12029](https://doi.org/10.1111/phpe.12029)
    - **JSTR / CoT-RASP relevance:** Introduces the Erotetic Theory of Reasoning (ETR), modeling inference as treating premises as questions answered by maximally strong mental alternatives, explaining illusory inferences and disjunctive fallacies. Directly inspires JSTR's cognitive framing: greedy/marginal selection over alternatives mirrors erotetic shortcuts that succeed on single-model premises but systematically fail when multiple alternatives must be jointly maintained.

25. **`koralus2023reason`** — Philipp Koralus (2023). *Reason and Inquiry: The Erotetic Theory*. Oxford University Press, 2023. ISBN: 978-0198823766. DOI: [10.1093/oso/9780198823766.001.0001](https://doi.org/10.1093/oso/9780198823766.001.0001)
    - **JSTR / CoT-RASP relevance:** Develops the full unified erotetic framework showing how the exact same question-answering dynamics produce both systematic fallacies and (at "erotetic equilibrium") normative validity. Connects naturally to our CoT-RASP account of how iterative querying/backtracking moves an agent from fast illusory commitments toward globally consistent joint selections.

26. **`richardson2026theory`** — Andrew Keenan Richardson, Ryan Othniel Kearns, Sean Moss, Vincent Wang-Maścianica, and Philipp Koralus (2026). *Theory-Grounded Evaluation of Human-Like Fallacy Patterns in LLM Reasoning*. In *International Conference on Learning Representations (ICLR 2026)*. [arXiv:2506.11128](https://arxiv.org/abs/2506.11128)
    - **JSTR / CoT-RASP relevance:** Evaluates 38 LLMs on 383 `PyETR`-generated formal problems and discovers inverse scaling in error structure: stronger LLMs produce a *higher* proportion of ETR-predicted human fallacies and exhibit human-like premise order effects. Provides direct empirical backing for JSTR's claim that LLM reasoning errors are not random noise but structured consequences of resource-bounded alternative selection.

27. **`johnsonlaird1983mental`** — Philip N. Johnson-Laird (1983). *Mental Models: Towards a Cognitive Science of Language, Inference, and Consciousness*. Harvard University Press / Cambridge University Press, 1983.
    - **JSTR / CoT-RASP relevance:** Foundational formulation of Mental Models Theory (MMT), proposing that deductive difficulty scales with the number of distinct mental models (alternative possibilities) that must be held simultaneously in working memory. Directly parallels our resource-bounded width parameter in CoT-RASP and backtrack-width stratification in Zebra puzzles.

28. **`johnsonlaird2010mental`** — Philip N. Johnson-Laird (2010). *Mental models and human reasoning*. *Proceedings of the National Academy of Sciences (PNAS)*, 107(43):18243–18250, 2010. DOI: [10.1073/pnas.1012933107](https://doi.org/10.1073/pnas.1012933107)
    - **JSTR / CoT-RASP relevance:** Synthesizes Mental Model Theory's predictions that working-memory limits cause reasoners to focus on initial true models while neglecting counterexamples and falsifying alternatives. Connects human model-count bottlenecks to our empirical finding that LLMs collapse when required to maintain and compare multiple competing partial assignments simultaneously.

---

## 5. Combinatorial Optimization, Submodularity, Greedy Gap, and Frustration

29. **`nemhauser1978analysis`** — George L. Nemhauser, Laurence A. Wolsey, and Marshall L. Fisher (1978). *An analysis of approximations for maximizing submodular set functions—I*. *Mathematical Programming*, 14:265–294, 1978. DOI: [10.1007/BF01588971](https://doi.org/10.1007/BF01588971)
    - **JSTR / CoT-RASP relevance:** Proves the classic $(1 - 1/e)$ approximation guarantee for greedy maximization of monotone submodular set functions. Serves as the theoretical foil for our Autobattler / Frustrated Hypergraph / Dinner Party organism: autoregressive token-by-token selection behaves like greedy marginal maximization, which succeeds on submodular objectives but fails catastrophically under supermodular synergies and negative-weight frustration.

30. **`gamarnik2021overlap`** — David Gamarnik (2021). *The overlap gap property: A topological barrier to optimizing over random structures*. *Proceedings of the National Academy of Sciences (PNAS)*, 118(41), 2021. DOI: [10.1073/pnas.2108492118](https://doi.org/10.1073/pnas.2108492118) | [arXiv:2109.14409](https://arxiv.org/abs/2109.14409)
    - **JSTR / CoT-RASP relevance:** Formalizes the Overlap Gap Property (OGP) as a geometric barrier ruling out stable, local, and low-depth algorithms for optimizing over random combinatorial structures. Provides the complexity-theoretic backdrop for why our Frustrated Hypergraph / Dinner Party instances defeat smooth, shallow, or greedy transformer heuristics even at moderate sizes.

31. **`mezard2009information`** — Marc Mézard and Andrea Montanari (2009). *Information, Physics, and Computation*. Oxford University Press, 2009. DOI: [10.1093/acprof:oso/9780198570837.001.0001](https://doi.org/10.1093/acprof:oso/9780198570837.001.0001)
    - **JSTR / CoT-RASP relevance:** Canonical reference connecting statistical-physics frustration, spin glasses, belief propagation, and phase transitions in random CSPs. Anchors the mathematical definitions of frustration and clustering transitions used in designing our Frustrated Hypergraph / Dinner Party and Zebra CSP organisms.

---

## 6. Optimizer's Curse and Noisy Search / Selection

32. **`smith2006optimizers`** — James E. Smith and Robert L. Winkler (2006). *The Optimizer's Curse: Skepticism and Postdecision Surprise in Decision Analysis*. *Management Science*, 52(3):311–322, 2006. DOI: [10.1287/mnsc.1050.0451](https://doi.org/10.1287/mnsc.1050.0451)
    - **JSTR / CoT-RASP relevance:** Proves that selecting the maximum over $M$ noisy value estimates induces systematic upward bias ("postdecision surprise") that grows with candidate pool size $M$ and estimation variance. Directly formalizes the selection-noise mechanism in JSTR when a model scores or filters many combinatorial candidates (e.g., Autobattler compositions or Zebra branches) using an imperfect internal heuristic.

33. **`gao2023scaling`** — Leo Gao, John Schulman, and Jacob Hilton (2023). *Scaling Laws for Reward Model Overoptimization*. In *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*. [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)
    - **JSTR / CoT-RASP relevance:** Quantifies Goodhart's Law / reward overoptimization in Best-of-$N$ and RL against imperfect proxy reward models, deriving predictable degradation curves as optimization pressure grows. Provides the direct modern LLM instantiation of Smith & Winkler's Optimizer's Curse, reinforcing why unverified test-time selection degrades on high-combinatorial-search organisms.

---

## 7. Test-Time Compute and Search vs. Verification

34. **`snell2025scaling`** — Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar (2025). *Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning*. In *International Conference on Learning Representations (ICLR 2025)*. [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
    - **JSTR / CoT-RASP relevance:** Demonstrates that compute-optimal allocation of test-time search (verifier-guided tree search vs. iterative revision) depends critically on problem difficulty and can outperform larger base models. Our paper refines this picture by showing *which* structural difficulty axes (serial depth vs. joint-selection arity vs. frustration) benefit from extra CoT tokens versus requiring external sound verification.

35. **`brown2024large`** — Bradley Brown, Jordan Juravsky, Ryan Ehrlich, Ronald Clark, Quoc V. Le, Christopher Ré, and Azalia Mirhoseini (2024). *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*. Preprint, July 2024. [arXiv:2407.21787](https://arxiv.org/abs/2407.21787)
    - **JSTR / CoT-RASP relevance:** Shows that pass@$k$ coverage scales log-linearly across orders of magnitude with repeated sampling, yielding large gains in automatically verifiable domains while plateauing under majority voting or reward models when verification is noisy. Directly supports JSTR's separation between candidate generation and reliable joint verification.

36. **`yao2023tree`** — Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, and Karthik Narasimhan (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023, Oral)*. [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)
    - **JSTR / CoT-RASP relevance:** Generalizes linear CoT to explicit tree search (BFS/DFS) with lookahead and backtracking over intermediate thought units. Serves as the canonical algorithmic baseline for externalizing backtracking in our Zebra and Frustrated Hypergraph organisms when linear CoT hits its joint-selection cliff.

37. **`huang2024large`** — Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, and Denny Zhou (2024). *Large Language Models Cannot Self-Correct Reasoning Yet*. In *International Conference on Learning Representations (ICLR 2024)*. [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
    - **JSTR / CoT-RASP relevance:** Demonstrates that intrinsic self-correction without external oracle feedback fails to improve—and often degrades—LLM reasoning accuracy. Supports our theoretical argument that without an asymmetry making verification strictly easier than joint selection in CoT-RASP, naive self-refinement cannot overcome selection cliffs.

38. **`stechly2025selfverification`** — Kaya Stechly, Karthik Valmeekam, and Subbarao Kambhampati (2025). *On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks*. In *International Conference on Learning Representations (ICLR 2025)*. [arXiv:2402.08115](https://arxiv.org/abs/2402.08115)
    - **JSTR / CoT-RASP relevance:** Evaluates iterative self-critique on Game of 24, Graph Coloring, and STRIPS planning, showing performance collapse under LLM self-verification versus strong gains with a sound external verifier (LLM-Modulo). Directly parallels our CSP/hypergraph findings: approximate internal verifiers fall prey to the Optimizer's Curse, whereas exact constraint checkers unlock test-time search.

39. **`song2025mind`** — Yuda Song, Hanlin Zhang, Carson Eisenach, Sham Kakade, Dean Foster, and Udaya Ghai (2025). *Mind the Gap: Examining the Self-Improvement Capabilities of Large Language Models*. In *International Conference on Learning Representations (ICLR 2025)*. [arXiv:2412.02674](https://arxiv.org/abs/2412.02674)
    - **JSTR / CoT-RASP relevance:** Formalizes the Generation-Verification Gap (GV-Gap), proving that self-improvement depends on verification precision exceeding generation accuracy and showing that the GV-Gap scales with pre-training compute and CoT verification. Bridges our theoretical CoT-RASP resource bounds for verification versus generation directly to empirical test-time scaling across our four model organisms.

---

## Complete BibTeX Entries

```bibtex
% ============================================================================
% 1. RASP, RASP-L, C-RASP, CoT-RASP, and Transformer Circuit Expressivity
% ============================================================================

@inproceedings{weiss2021thinking,
  title     = {Thinking Like Transformers},
  author    = {Weiss, Gail and Goldberg, Yoav and Yahav, Eran},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  year      = {2021},
  eprint    = {2106.06981},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2106.06981}
}

@inproceedings{zhou2024algorithms,
  title     = {What Algorithms Can Transformers Learn? A Study in Length Generalization},
  author    = {Zhou, Hattie and Bradley, Arwen and Littwin, Etai and Razin, Noam and Saremi, Omid and Susskind, Josh and Bengio, Samy and Nakkiran, Preetum},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2310.16028},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2310.16028}
}

@inproceedings{yang2024counting,
  title     = {Counting Like Transformers: Compiling Temporal Counting Logic Into Softmax Transformers},
  author    = {Yang, Andy and Chiang, David},
  booktitle = {Conference on Language Models (COLM)},
  year      = {2024},
  eprint    = {2404.04393},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2404.04393}
}

@misc{jiang2025softmax,
  title         = {Softmax Transformers are Turing-Complete},
  author        = {Jiang, Hongjian and Hahn, Michael and Zetzsche, Georg and Lin, Anthony Widjaja},
  year          = {2025},
  eprint        = {2511.20038},
  archivePrefix = {arXiv},
  primaryClass  = {cs.FL},
  url           = {https://arxiv.org/abs/2511.20038}
}

@article{merrill2023parallelism,
  title         = {The Parallelism Tradeoff: Limitations of Log-Precision Transformers},
  author        = {Merrill, William and Sabharwal, Ashish},
  journal       = {Transactions of the Association for Computational Linguistics (TACL)},
  year          = {2023},
  eprint        = {2207.00729},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2207.00729}
}

@inproceedings{merrill2024expressive,
  title     = {The Expressive Power of Transformers with Chain of Thought},
  author    = {Merrill, William and Sabharwal, Ashish},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2310.07923},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2310.07923}
}

@inproceedings{merrill2024illusion,
  title     = {The Illusion of State in State-Space Models},
  author    = {Merrill, William and Petty, Jackson and Sabharwal, Ashish},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year      = {2024},
  eprint    = {2404.08819},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2404.08819}
}

@inproceedings{sanford2023representational,
  title     = {Representational Strengths and Limitations of Transformers},
  author    = {Sanford, Clayton and Hsu, Daniel J. and Telgarsky, Matus},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023},
  eprint    = {2306.02896},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2306.02896}
}

@inproceedings{sanford2024transformers,
  title     = {Transformers, Parallel Computation, and Logarithmic Depth},
  author    = {Sanford, Clayton and Hsu, Daniel and Telgarsky, Matus},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year      = {2024},
  eprint    = {2402.09268},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2402.09268}
}

@inproceedings{li2024chain,
  title     = {Chain of Thought Empowers Transformers to Solve Inherently Serial Problems},
  author    = {Li, Zhiyuan and Liu, Hong and Zhou, Denny and Ma, Tengyu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2402.12875},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2402.12875}
}

@inproceedings{feng2023towards,
  title     = {Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective},
  author    = {Feng, Guhao and Zhang, Bohang and Gu, Yun-Tian and Ye, Haotian and He, Di and Wang, Liwei},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023},
  eprint    = {2305.15408},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2305.15408}
}

@inproceedings{liu2023transformers,
  title     = {Transformers Learn Shortcuts to Automata},
  author    = {Liu, Bingbin and Ash, Jordan T. and Goel, Surbhi and Krishnamurthy, Akshay and Zhang, Cyril},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2210.10749},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2210.10749}
}

@inproceedings{xu2026cot,
  title     = {A Formal Comparison Between Chain of Thought and Latent Thought},
  author    = {Xu, Kevin and Sato, Issei},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {Originally released as ``To CoT or To Loop? A Formal Comparison Between Chain-of-Thought and Looped Transformers'' (arXiv:2505.19245; updated as arXiv:2509.25239)},
  eprint    = {2505.19245},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2505.19245}
}

@inproceedings{nie2025llada,
  title     = {Large Language Diffusion Models},
  author    = {Nie, Shen and Zhu, Fengqi and You, Zebin and Zhang, Xiaolu and Ou, Jingyang and Hu, Jun and Zhou, Jun and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {38},
  year      = {2025},
  eprint    = {2502.09992},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.09992}
}

@inproceedings{ni2026flexibility,
  title     = {The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models},
  author    = {Ni, Zanlin and Wang, Shenzhi and Yue, Yang and Yu, Tianyu and Zhao, Weilin and Hua, Yeguo and Chen, Tianyi and Song, Jun and Yu, Cheng and Zheng, Bo and Huang, Gao},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2601.15165},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2601.15165}
}

% ============================================================================
% 2. Zebra Puzzles, CSPs, and Scaling Cliffs
% ============================================================================

@inproceedings{lin2025zebralogic,
  title     = {ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning},
  author    = {Lin, Bill Yuchen and Le Bras, Ronan and Richardson, Kyle and Sabharwal, Ashish and Poovendran, Radha and Clark, Peter and Choi, Yejin},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year      = {2025},
  eprint    = {2502.01100},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.01100}
}

@inproceedings{tyagi2024step,
  title     = {Step-by-Step Reasoning to Solve Grid Puzzles: Where do LLMs Falter?},
  author    = {Tyagi, Nemika and Parmar, Mihir and Kulkarni, Mohith and RRV, Aswin and Patel, Nisarg and Nakamura, Mutsumi and Mitra, Arindam and Baral, Chitta},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2024},
  eprint    = {2407.14790},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2407.14790}
}

@misc{bruun2025multizebralogic,
  title         = {MultiZebraLogic: A Multilingual Logical Reasoning Benchmark},
  author        = {Bruun, Sofie Helene and Smart, Dan Saattrup},
  year          = {2025},
  eprint        = {2511.03553},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2511.03553}
}

@misc{shojaee2025illusion,
  title         = {The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity},
  author        = {Shojaee, Parshin and Mirzadeh, Iman and Alizadeh, Keivan and Horton, Maxwell and Bengio, Samy and Farajtabar, Mehrdad},
  year          = {2025},
  eprint        = {2506.06941},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2506.06941}
}

% ============================================================================
% 3. Game of Set, Match-k, and Cap Sets
% ============================================================================

@inproceedings{wu2024reasoning,
  title     = {Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks},
  author    = {Wu, Zhaofeng and Qiu, Linlu and Ross, Alexis and Aky{\"u}rek, Ekin and Chen, Boyuan and Wang, Bailin and Kim, Najoung and Andreas, Jacob and Kim, Yoon},
  booktitle = {Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)},
  year      = {2024},
  eprint    = {2307.02477},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2307.02477}
}

@inproceedings{altabaa2024abstractors,
  title     = {Abstractors and Relational Cross-Attention: An Inductive Bias for Explicit Relational Reasoning in Transformers},
  author    = {Altabaa, Awni and Webb, Taylor and Cohen, Jonathan D. and Lafferty, John},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2304.00195},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2304.00195}
}

@article{romeraparedes2024funsearch,
  title   = {Mathematical discoveries from program search with large language models},
  author  = {Romera-Paredes, Bernardino and Barekatain, Mohammadamin and Novikov, Alexander and Balog, Matej and Kumar, M. Pawan and Dupont, Emilien and Ruiz, Francisco J. R. and Ellenberg, Jordan S. and Wang, Pengming and Fawzi, Omar and Kohli, Pushmeet and Fawzi, Alhussein},
  journal = {Nature},
  year    = {2024},
  doi     = {10.1038/s41586-023-06924-6},
  url     = {https://doi.org/10.1038/s41586-023-06924-6}
}

@article{ellenberg2017large,
  title   = {On large subsets of $\mathbb{F}_q^n$ with no three-term arithmetic progression},
  author  = {Ellenberg, Jordan S. and Gijswijt, Dion},
  journal = {Annals of Mathematics},
  volume  = {185},
  number  = {1},
  pages   = {339--343},
  year    = {2017},
  doi     = {10.4007/annals.2017.185.1.8},
  url     = {https://doi.org/10.4007/annals.2017.185.1.8}
}

% ============================================================================
% 4. Cognitive Theories of Reasoning (ETR & Mental Models)
% ============================================================================

@article{koralus2013erotetic,
  title   = {The Erotetic Theory of Reasoning: Bridges between Formal Semantics and the Psychology of Deductive Inference},
  author  = {Koralus, Philipp and Mascarenhas, Salvador},
  journal = {Philosophical Perspectives},
  volume  = {27},
  number  = {1},
  pages   = {312--365},
  year    = {2013},
  doi     = {10.1111/phpe.12029},
  url     = {https://doi.org/10.1111/phpe.12029}
}

@book{koralus2023reason,
  title     = {Reason and Inquiry: The Erotetic Theory},
  author    = {Koralus, Philipp},
  publisher = {Oxford University Press},
  year      = {2023},
  isbn      = {978-0198823766},
  doi       = {10.1093/oso/9780198823766.001.0001},
  url       = {https://doi.org/10.1093/oso/9780198823766.001.0001}
}

@inproceedings{richardson2026theory,
  title     = {Theory-Grounded Evaluation of Human-Like Fallacy Patterns in LLM Reasoning},
  author    = {Richardson, Andrew Keenan and Kearns, Ryan Othniel and Moss, Sean and Wang-Ma{\'s}cianica, Vincent and Koralus, Philipp},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2506.11128},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2506.11128}
}

@book{johnsonlaird1983mental,
  title     = {Mental Models: Towards a Cognitive Science of Language, Inference, and Consciousness},
  author    = {Johnson-Laird, Philip N.},
  publisher = {Harvard University Press},
  year      = {1983}
}

@article{johnsonlaird2010mental,
  title   = {Mental models and human reasoning},
  author  = {Johnson-Laird, Philip N.},
  journal = {Proceedings of the National Academy of Sciences (PNAS)},
  volume  = {107},
  number  = {43},
  pages   = {18243--18250},
  year    = {2010},
  doi     = {10.1073/pnas.1012933107},
  url     = {https://doi.org/10.1073/pnas.1012933107}
}

% ============================================================================
% 5. Combinatorial Optimization, Submodularity, Greedy Gap, and Frustration
% ============================================================================

@article{nemhauser1978analysis,
  title   = {An analysis of approximations for maximizing submodular set functions---I},
  author  = {Nemhauser, George L. and Wolsey, Laurence A. and Fisher, Marshall L.},
  journal = {Mathematical Programming},
  volume  = {14},
  pages   = {265--294},
  year    = {1978},
  doi     = {10.1007/BF01588971},
  url     = {https://doi.org/10.1007/BF01588971}
}

@article{gamarnik2021overlap,
  title         = {The overlap gap property: A topological barrier to optimizing over random structures},
  author        = {Gamarnik, David},
  journal       = {Proceedings of the National Academy of Sciences (PNAS)},
  volume        = {118},
  number        = {41},
  year          = {2021},
  doi           = {10.1073/pnas.2108492118},
  eprint        = {2109.14409},
  archivePrefix = {arXiv},
  url           = {https://doi.org/10.1073/pnas.2108492118}
}

@book{mezard2009information,
  title     = {Information, Physics, and Computation},
  author    = {M{\'e}zard, Marc and Montanari, Andrea},
  publisher = {Oxford University Press},
  year      = {2009},
  doi       = {10.1093/acprof:oso/9780198570837.001.0001},
  url       = {https://doi.org/10.1093/acprof:oso/9780198570837.001.0001}
}

% ============================================================================
% 6. Optimizer's Curse and Noisy Search / Selection
% ============================================================================

@article{smith2006optimizers,
  title   = {The Optimizer's Curse: Skepticism and Postdecision Surprise in Decision Analysis},
  author  = {Smith, James E. and Winkler, Robert L.},
  journal = {Management Science},
  volume  = {52},
  number  = {3},
  pages   = {311--322},
  year    = {2006},
  doi     = {10.1287/mnsc.1050.0451},
  url     = {https://doi.org/10.1287/mnsc.1050.0451}
}

@inproceedings{gao2023scaling,
  title     = {Scaling Laws for Reward Model Overoptimization},
  author    = {Gao, Leo and Schulman, John and Hilton, Jacob},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year      = {2023},
  eprint    = {2210.10760},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2210.10760}
}

% ============================================================================
% 7. Test-Time Compute and Search vs. Verification
% ============================================================================

@inproceedings{snell2025scaling,
  title     = {Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning},
  author    = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2408.03314},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2408.03314}
}

@misc{brown2024large,
  title         = {Large Language Monkeys: Scaling Inference Compute with Repeated Sampling},
  author        = {Brown, Bradley and Juravsky, Jordan and Ehrlich, Ryan and Clark, Ronald and Le, Quoc V. and R{\'e}, Christopher and Mirhoseini, Azalia},
  year          = {2024},
  eprint        = {2407.21787},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2407.21787}
}

@inproceedings{yao2023tree,
  title     = {Tree of Thoughts: Deliberate Problem Solving with Large Language Models},
  author    = {Yao, Shunyu and Yu, Dian and Zhao, Jeffrey and Shafran, Izhak and Griffiths, Thomas L. and Cao, Yuan and Narasimhan, Karthik},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  year      = {2023},
  eprint    = {2305.10601},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2305.10601}
}

@inproceedings{huang2024large,
  title     = {Large Language Models Cannot Self-Correct Reasoning Yet},
  author    = {Huang, Jie and Chen, Xinyun and Mishra, Swaroop and Zheng, Huaixiu Steven and Yu, Adams Wei and Song, Xinying and Zhou, Denny},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2310.01798},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2310.01798}
}

@inproceedings{stechly2025selfverification,
  title     = {On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks},
  author    = {Stechly, Kaya and Valmeekam, Karthik and Kambhampati, Subbarao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2402.08115},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2402.08115}
}

@inproceedings{song2025mind,
  title     = {Mind the Gap: Examining the Self-Improvement Capabilities of Large Language Models},
  author    = {Song, Yuda and Zhang, Hanlin and Eisenach, Carson and Kakade, Sham and Foster, Dean and Ghai, Udaya},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2412.02674},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2412.02674}
}
```
