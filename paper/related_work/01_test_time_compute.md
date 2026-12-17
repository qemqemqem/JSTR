# Related work 01: Test-time compute scaling and reasoning-length behaviour

Literature search done 2026-12-16 for "How LLM Compute Scales on NP-Hard Joint Selection".
Every entry below was checked against its arXiv, OpenReview, ACL Anthology, PMLR, conference or publisher page on that date. The "Read" line says what was actually read. "Targeted passages" means the full-text HTML was searched for specific passages, not read end to end. Numbers are quoted only where they were seen on those pages.

Citation keys use the year of first public posting (for example `snell2024scaling` for the arXiv 2024 / ICLR 2025 paper). The older `paper/references.md` uses `snell2025scaling` for the same Snell et al. paper, and the same keys as here for `lin2025zebralogic` and `shojaee2025illusion`. Reconcile the keys when merging.

---

## 1. Synthesis

The test-time-compute literature agrees that reasoning models spend more thinking tokens on harder inputs (DeepSeek-R1; Snell et al.), and that they do it imperfectly. They think too long on easy items (Chen et al.; Su et al.), accuracy is not monotone in thinking length (Gema et al.; Ghosal et al.), and effort falls once problems pass a complexity threshold (Shojaee et al.; Estermann & Wattenhofer).

Our closest neighbours each measure thinking tokens against one controlled size variable:
- Tents grid area: roughly linear for R1 and o3-mini.
- Planning-puzzle size: effort rises, then falls.
- ZebraLogic Z3 solver conflicts: about 400 hidden tokens per conflict, levelling off above about 30 conflicts.
- 3-SAT input size: R1's output tokens "grow polynomially with input tokens".
- BAPO-hard tasks: approximately linear in input size, with matching lower bounds.
- Simple arithmetic and algorithmic tasks: output length follows a power law in instance size.
- Blocksworld: about 47 tokens per optimal plan step.

The pre-emption risk is real but partial. Bohnet et al. (2026) already argue that thinking tokens turn "an exponentially large joint search space" into "a linear sequence" on planning problems. Hazra et al. (2025) already report polynomial token growth with input size on NP-complete 3-SAT. So we should not claim to be the first to observe polynomial thinking on a problem with an exponential search space.

We found no paper that, on an NP-hard task, varies description length (n·s) separately from search-space size (2^n) in a factorial design, converts tokens into units of a measured single-evaluation cost, and reports a separate exponent for each knob (our b_s ≈ 0.98 against b_C ≈ 0.18 on log 2^n). That combination is where our novelty lies.

ZebraLogic is the main contrast. There, tokens track how much search a solver needed (conflicts), not the raw search space. This suggests a check worth running on our data: do our residual tokens track a comparable measure of search effort, such as exact-solver nodes left after pruning?

Palod et al. warn that trace length can track true complexity only loosely outside the training distribution. Our Block 1 ruler and trace coding partly answer this, but we should cite the caveat when we read tokens as "effort".

For Protocol B, the right frame is the budget-control work (s1, L1, TALE) together with Rodionov et al., who show that surrounding context shortens reasoning by up to 74%. A stated budget or an attached tool schema is itself context of this kind, so our tool-schema mode shift has published precedent in kind. Within this test-time-compute literature we found no paper on a priced tool eating a shared token budget; the tool-use literature is reviewed separately.

Our grid stays below the collapse regime (96% optimal), so unlike Shojaee et al. and Estermann & Wattenhofer we see no fall in effort. The planned n = 16–24 extension is where that comparison can be tested.

---

## 2. Core papers (15)

### 2.1 Framing: test-time compute and reasoning-model reports

**`snell2024scaling`**
- **Authors:** Charlie Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar (2024 arXiv; 2025 venue)
- **Title:** Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning
- **Venue:** ICLR 2025. The arXiv v1 title ends "...than Scaling Model Parameters".
- **URL:** https://arxiv.org/abs/2408.03314 ; https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html
- **Read:** arXiv abstract page; ICLR proceedings page (venue and title).
- **What it shows:** Two ways to spend test-time compute, verifier-guided search and adaptive revision, are compared. Which one works best depends on prompt difficulty, so allocating compute per prompt by difficulty improves efficiency "more than 4x compared to a best-of-N baseline". In a FLOPs-matched comparison, on problems where the small model has non-trivial success, test-time compute can "outperform a 14x larger model".
- **Relation to us:** Framing neighbour. Snell et al. allocate compute from outside the model, by difficulty estimated from model behaviour. We measure how a reasoning model allocates its own thinking against two structural difficulty variables, and find that only one of them (amount of code) drives it.

**`deepseek2025r1`**
- **Authors:** DeepSeek-AI; Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, et al. (2025)
- **Title:** DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning (arXiv title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning")
- **Venue:** Nature 645, 633–638 (2025), doi:10.1038/s41586-025-09422-z
- **URL:** https://arxiv.org/abs/2501.12948 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12443585/
- **Read:** arXiv abstract page; targeted passages of the arXiv v2 HTML full text; PMC copy of the Nature article (citation and the token-efficiency passage).
- **What it shows:** Training with reinforcement learning alone yields long chain-of-thought reasoning, and R1-Zero shows "a steady increase in thinking time throughout training". The paper states that the model "uses fewer tokens to solve simple tasks" and generates more for complex ones, and in its limitations notes "excessive reasoning" on simpler questions.
- **Relation to us:** Supports and refines. R1 makes the qualitative claim that tokens follow complexity; we quantify it for a later model from the same lab (deepseek-v4.1-flash). "Complexity" turns out to mean the amount of code to read, not the size of the search space.

### 2.2 Thinking tokens against a controlled size or difficulty variable (closest neighbours)

**`estermann2025reasoning`**
- **Authors:** Benjamin Estermann, Roger Wattenhofer (2025)
- **Title:** Reasoning Effort and Problem Complexity: A Scaling Analysis in LLMs
- **Venue:** ICLR 2025 Workshop on Reasoning and Planning for LLMs (poster)
- **URL:** https://arxiv.org/abs/2503.15113 ; https://iclr.cc/virtual/2025/32710
- **Read:** full text (arXiv HTML v1, via targeted extraction); ICLR virtual page for venue.
- **What it shows:** On the Tents puzzle, which has a known linear-time solution, problem size is grid area. DeepSeek R1 and o3-mini show "a roughly linear increase in reasoning effort with problem size". For o3-mini, effort "peaks around a problem size of 100" cells and then falls, and no model solved puzzles larger than 100 cells. No R² values or slopes are given in the text.
- **Relation to us:** Closest method neighbour: tokens regressed on a manipulated size variable. Their single knob (grid area) mixes input length with search difficulty. Our factorial design separates the two and finds that tokens follow the input-length knob on an NP-hard task.

**`shojaee2025illusion`**
- **Authors:** Parshin Shojaee, Iman Mirzadeh, Keivan Alizadeh, Maxwell Horton, Samy Bengio, Mehrdad Farajtabar (2025)
- **Title:** The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity
- **Venue:** NeurIPS 2025 (per the arXiv comment)
- **URL:** https://arxiv.org/abs/2506.06941
- **Read:** arXiv abstract page.
- **What it shows:** In controllable puzzle environments, reasoning effort "increases with problem complexity up to a point, then declines despite having remaining token budget", and accuracy collapses beyond a threshold. Standard and reasoning models fall into three regimes: low, medium and high complexity.
- **Relation to us:** Contrast. Over our grid, accuracy stays at 96% and we see no fall in effort, so we are below their collapse regime. Their complexity knob (puzzle size N) changes both the length of the solution and the search, whereas ours keeps the answer format fixed.
- **Caveat:** Lawsen (2025, secondary list) argues that some of their collapse comes from output-token limits. Our 65,536-token ceiling, with 197 of 200 runs finishing under it, should be stated explicitly in response.

**`lin2025zebralogic`**
- **Authors:** Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, Yejin Choi (2025)
- **Title:** ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning
- **Venue:** ICML 2025
- **URL:** https://arxiv.org/abs/2502.01100
- **Read:** arXiv abstract page; targeted passages of the HTML full text (Sec. 6.1 and the sampling results).
- **What it shows:** On logic-grid constraint-satisfaction puzzles of controlled search-space size, accuracy falls sharply as complexity grows (the "curse of complexity"), and this "persists even with larger models and increased inference-time computation". o1 models use about "400 hidden reasoning tokens per conflict" for puzzles with fewer than 20 Z3 conflicts. This scaling "plateaus when Z3 conflicts exceed 30", and incorrect answers usually use more hidden tokens than correct ones.
- **Relation to us:** The most important contrast. Their tokens track how much search a solver needed, while ours are nearly flat in raw 2^n. We should test whether our residual tokens track an analogous measure of search effort after pruning; if they do, our "flat in 2^n" finding is better stated as "the instances need little real search once the code has been analysed".

**`hazra2025sat`**
- **Authors:** Rishi Hazra, Gabriele Venturato, Pedro Zuidberg Dos Martires, Luc De Raedt (2025)
- **Title:** Have Large Language Models Learned to Reason? A Characterization via 3-SAT Phase Transition
- **Venue:** arXiv preprint, an updated version of arXiv:2408.07215
- **URL:** https://arxiv.org/abs/2504.03930
- **Read:** arXiv abstract page; targeted passages of the HTML full text (Sec. 5.2, Sec. 6, Fig. 7 caption).
- **What it shows:** On random 3-SAT around the phase transition (3–10 variables, at most 110 clauses), DeepSeek R1 beats the other LLMs tested. For R1, "the number of generated tokens increases with α", tokens "remain high even in the Easy overconstrained region", and "R1's output tokens grow polynomially with input tokens". No exponent is reported.
- **Relation to us:** **Partial pre-emption.** It already reports polynomial token growth with input size on an NP-complete problem. Input size and search space move together in their design (both rise with the number of variables), so the two are not separated as in our design. The search space is also small (at most 2^10).

**`tomlinson2026bapo`**
- **Authors:** Kiran Tomlinson, Tobias Schnabel, Adith Swaminathan, Jennifer Neville (2026)
- **Title:** Reasoning about Reasoning: BAPO Bounds on Chain-of-Thought Token Complexity in LLMs
- **Venue:** ICML 2026 (PMLR 306:121412–121442)
- **URL:** https://arxiv.org/abs/2602.02909 ; https://proceedings.mlr.press/v306/tomlinson26a.html
- **Read:** arXiv abstract page; PMLR page; targeted passages of the HTML full text (experiments).
- **What it shows:** The paper proves that three canonical BAPO-hard tasks (majority, triplet matching, graph reachability) need chain-of-thought tokens that grow linearly in input size n, and gives matching or near-matching constructions. With GPT-5.2 and Gemini 2.5 Pro at n up to 101, it reports "approximately linear scaling in the number of tokens used" (Gemini: "8000–9000 at n=101"). Accuracy "rapidly degrades to random guessing" when reasoning is disabled or minimised.
- **Relation to us:** Theory neighbour that supports our reading. Thinking tokens being linear in the amount of input to process is what a lower bound on reading and tracking predicts, and we see the same on an NP-hard task where the search space would allow far more. Their tasks are in P, so they say nothing about how tokens relate to the search space.

**`laber2026scaling`**
- **Authors:** Moritz Laber, Zohair Shafi, Germans Savcisens, Brennan Klein, Matteo Chinazzi, Samuel V. Scarpino, Albert-László Barabási, Alessandro Vespignani, Tina Eliassi-Rad (2026)
- **Title:** Scaling of Capability and Efficiency at Inference Time in Large Reasoning Models
- **Venue:** arXiv preprint; poster at the NeurIPS 2026 workshop "AXIOM: Foundations of Efficient Deep Learning"
- **URL:** https://arxiv.org/abs/2609.27166 ; https://neurips.cc/virtual/2026/156980
- **Read:** arXiv abstract page; NeurIPS workshop page; targeted passages of the HTML full text (task definitions, exponents).
- **What it shows:** Using hierarchical Bayesian models on DeepSeek-R1-Distill models across four tasks (addition, brackets, parity, index), the probability of success decays roughly exponentially with instance size. "Among correctly solved instances, output length grows as a power law with instance size", with no systematic change in the exponent across model size. The one exponent reported in the text, for index, has posterior means "ranging from 0.52 to 0.57".
- **Relation to us:** Method neighbour: power-law fits of tokens against instance size. Our regression differs in having two orthogonal knobs on an NP-hard task, a per-evaluation ruler, and much larger thinking budgets.

**`bohnet2026planning`**
- **Authors:** Bernd Bohnet, Michael C. Mozer, Kevin Swersky, Wil Cunningham, Aaron Parisi, Kathleen Kenealy, Noah Fiedel (2026)
- **Title:** Analysis of Optimality of Large Language Models on Planning Problems
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2604.02910
- **Read:** arXiv abstract page; targeted passages of the HTML full text (Secs. 4, 5.3, 6, limitations).
- **What it shows:** On Blocksworld and a generalized Path-Star graph task, reasoning LLMs stay near optimal plan length and beat the LAMA planner on complex multi-goal problems. For Gemini 3 Pro, successful plans use "approximately 47 tokens per optimal plan step" (a linear trend in plan length). The authors interpret thought tokens as a working memory that "reduces an exponentially large joint search space to a linear sequence of manageable multihop lookups". The token analysis covers only Gemini 3 Pro, and the paper does not plot tokens against width, goals or search-space size.
- **Relation to us:** **The strongest conceptual pre-emption.** It makes the "linear thinking on an exponential search" claim for planning. We differ in several ways: our explanatory variable is input description length rather than solution length, the two knobs are separated factorially, the model is an open-weights one, and tokens are expressed in units of a measured single-evaluation cost. Cite it prominently and position our result as an independent, controlled confirmation on a different NP-hard family.

**`palod2025performative`**
- **Authors:** Vardhan Palod, Karthik Valmeekam, Kaya Stechly, Subbarao Kambhampati (2025)
- **Title:** Performative Thinking? The Brittle Correlation Between CoT Length and Problem Complexity
- **Venue:** NeurIPS 2025 First Workshop on Efficient Reasoning (poster)
- **URL:** https://arxiv.org/abs/2509.07339 ; https://neurips.cc/virtual/2025/126749
- **Read:** arXiv abstract page; NeurIPS workshop page; targeted passages of the HTML full text.
- **What it shows:** A transformer of about 380M parameters is trained from scratch on A* search traces for mazes, with difficulty defined as the number of A* operations. Trace length follows true complexity on mazes like those in training, but on out-of-distribution mazes the two "only loosely correlate", and the model produces overly long traces even on trivial problems. The authors warn against reading trace length as "thinking effort"; no correlation coefficients are reported.
- **Relation to us:** A caveat to cite. Our token–complexity relation is tight (R² ≈ 0.79) and anchored by a separate single-evaluation calibration, but we should not claim that tokens equal computation. The trace evidence of static analysis carries that part of the argument.

### 2.3 Overthinking, underthinking and inverse scaling

**`chen2024overthinking`**
- **Authors:** Xingyu Chen, Jiahao Xu, Tian Liang, Zhiwei He, Jianhui Pang, Dian Yu, Linfeng Song, Qiuzhi Liu, Mengfei Zhou, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, Dong Yu (2024 arXiv; 2025 venue)
- **Title:** Do NOT Think That Much for 2+3=? On the Overthinking of Long Reasoning Models (arXiv subtitle: "...of o1-Like LLMs")
- **Venue:** ICML 2025, PMLR 267:9487–9499
- **URL:** https://arxiv.org/abs/2412.21187 ; https://proceedings.mlr.press/v267/chen25bx.html
- **Read:** arXiv abstract page; PMLR page.
- **What it shows:** o1-like models spend excessive compute on simple problems with little benefit. The paper introduces outcome- and process-level efficiency metrics, and a self-training method that cuts tokens while keeping accuracy on GSM8K, MATH500, GPQA and AIME.
- **Relation to us:** Contrast in framing. Their overthinking is measured against an easy-problem baseline. Our model's spend is about 19–47 single-evaluation equivalents, far below brute force, and about flat in 2^n, so on this task we see under-spending relative to the search space rather than overthinking, with high accuracy.

**`su2025between`**
- **Authors:** Jinyan Su, Jennifer Healey, Preslav Nakov, Claire Cardie (2025)
- **Title:** Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and Correctness in LLMs
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2505.00127
- **Read:** arXiv abstract page.
- **What it shows:** Models "overthink simple problems" and underthink harder ones, failing "to extend their reasoning when it is most needed", which suggests they misjudge difficulty.
- **Relation to us:** Contrast. In our task, length is well calibrated to one difficulty axis (code amount) and nearly ignores the other (2^n). With 96% accuracy that is appropriate rather than underthinking. It is a cleaner difficulty-calibration result than one based on difficulty estimated from accuracy.

**`gema2025inverse`**
- **Authors:** Aryo Pradipta Gema, Alexander Hägele, Runjin Chen, Andy Arditi, Jacob Goldman-Wetzler, Kit Fraser-Taliente, Henry Sleight, Linda Petrini, Julian Michael, Beatrice Alex, Pasquale Minervini, Yanda Chen, Joe Benton, Ethan Perez (2025)
- **Title:** Inverse Scaling in Test-Time Compute
- **Venue:** Transactions on Machine Learning Research (TMLR), 12/2025
- **URL:** https://arxiv.org/abs/2507.14417
- **Read:** arXiv abstract page.
- **What it shows:** The authors build tasks (counting with distractors, regression with spurious features, deduction with constraint tracking, and AI-risk probes) where longer reasoning lowers accuracy. They identify five failure modes, including distraction by irrelevant information and difficulty staying focused on complex deduction.
- **Relation to us:** Neighbour for the budget-trap finding. There, more reasoning hurts. In our trap, more tool calls hurt because they use up a shared budget. Both are cases where spending more test-time resources lowers accuracy, through different mechanisms, and we should say that ours is starvation, not distraction.

### 2.4 Budget control and context effects on reasoning length

**`muennighoff2025s1`**
- **Authors:** Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, Tatsunori Hashimoto (2025)
- **Title:** s1: Simple test-time scaling
- **Venue:** EMNLP 2025 (main), pp. 20275–20321, doi:10.18653/v1/2025.emnlp-main.1025
- **URL:** https://arxiv.org/abs/2501.19393 ; https://aclanthology.org/2025.emnlp-main.1025
- **Read:** arXiv abstract page; ACL Anthology page.
- **What it shows:** After fine-tuning on 1,000 curated reasoning traces (s1K), "budget forcing" controls thinking length: it ends thinking early, or extends it by appending "Wait". With it, s1-32B beats o1-preview on competition math "by up to 27%", and extending thinking takes AIME24 "from 50% to 57%".
- **Relation to us:** Method neighbour for Protocol B. Our forced-answer turn when the budget B runs out is the stopping half of budget forcing. Unlike s1, we state the budget to the model and let tool outputs draw on it.

**`rodionov2026reasoningshift`**
- **Authors:** Gleb Rodionov, Roman Garipov, George Yakushev (2026)
- **Title:** Reasoning Shift: How Context Silently Shortens LLM Reasoning
- **Venue:** COLM 2026 Workshop on Efficient Reasoning (spotlight)
- **URL:** https://arxiv.org/abs/2604.01161
- **Read:** arXiv abstract page (v4).
- **What it shows:** The same problem gets much shorter reasoning, "up to 74%" shorter than when posed in isolation, when it comes with long irrelevant context, inside multi-turn conversations, or as a subtask of a larger task. The shortening goes with fewer self-verification and uncertainty-management behaviours.
- **Relation to us:** Supports, and is precedent in kind for, our finding that attaching a tool schema changes the model's reasoning style. A tool schema and a budget statement are themselves context. It is also a confound to control: the No-Tool and Tool prompts in Protocol B differ in length and framing as well as in tool access.

---

## 3. Secondary papers (verified, shorter notes)

**`aggarwal2025l1`**: Pranjal Aggarwal, Sean Welleck (2025). *L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning.* COLM 2025. https://arxiv.org/abs/2503.04697. [Read: arXiv abstract page.] LCPO trains the model to meet a length target given in the prompt, trading cost against accuracy smoothly. It "outperforms the state-of-the-art S1 method for length control", and the 1.5B L1 beats GPT-4o at equal reasoning lengths. *Relation:* method context for stating a budget in the prompt. Our model was not trained to follow a budget, which may explain why stated budgets interact badly with tool use.

**`han2024tale`**: Tingxu Han, Zhenting Wang, Chunrong Fang, Shiyu Zhao, Shiqing Ma, Zhenyu Chen (2024 arXiv; 2025 venue). *Token-Budget-Aware LLM Reasoning.* Findings of ACL 2025, pp. 24842–24855. https://arxiv.org/abs/2412.18547 ; https://aclanthology.org/2025.findings-acl.1274. [Read: arXiv abstract page; ACL Anthology page.] Reasoning is "unnecessarily lengthy", and a token budget in the prompt compresses it, but results are sensitive to the budget chosen. TALE sets per-problem budgets by estimated complexity. *Relation:* precedent that a stated budget changes length. Our budget-in-prompt design inherits that sensitivity.

**`ghosal2025thinking`**: Soumya Suvra Ghosal, Souradip Chakraborty, Avinash Reddy, Yifu Lu, Mengdi Wang, Dinesh Manocha, Furong Huang, Mohammad Ghavamzadeh, Amrit Singh Bedi (2025). *Does Thinking More always Help? Mirage of Test-Time Scaling in Reasoning Models.* NeurIPS 2025. https://arxiv.org/abs/2506.04210. [Read: arXiv abstract page.] Extending thinking (for example with "Wait") first helps and then hurts ("overthinking"). A variance model explains the apparent gain, and parallel thinking beats extended thinking by up to 20% at equal budget. *Relation:* further evidence that more thinking is not monotone. It is not about how tokens scale with input.

**`wu2025whenmore`**: Yuyang Wu, Yifei Wang, Ziyu Ye, Tianqi Du, Stefanie Jegelka, Yisen Wang (2025). *When More is Less: Understanding Chain-of-Thought Length in LLMs.* arXiv preprint. https://arxiv.org/abs/2502.07266. [Read: arXiv abstract page.] Accuracy follows "an inverted U-shaped curve with CoT length". The optimal length grows with task difficulty and shrinks with model capability. *Relation:* theory for why the best length should depend on difficulty. Our data say which notion of difficulty (code amount) the model actually responds to.

**`wang2025underthinking`**: Yue Wang, Qiuzhi Liu, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Linfeng Song, Dian Yu, Juntao Li, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, Dong Yu (2025). *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv preprint. https://arxiv.org/abs/2501.18585. [Read: arXiv abstract page.] Frequent switching between reasoning threads correlates with wrong answers on hard math, and a thought-switching penalty (TIP) at decoding improves accuracy. *Relation:* a possible diagnostic for our failures and capped runs (8 of 200). We have not coded traces for this.

**`cuadron2025danger`**: Alejandro Cuadron et al. (16 authors) (2025). *The Danger of Overthinking: Examining the Reasoning-Action Dilemma in Agentic Tasks.* arXiv preprint. https://arxiv.org/abs/2502.08235. [Read: arXiv abstract page.] Across 4,018 SWE-Bench Verified trajectories, models that favour internal reasoning over acting in the environment ("analysis paralysis" and related patterns) resolve fewer issues. Choosing the run with lower overthinking improves performance "by almost 30%" while cutting cost by 43%. *Relation:* direct contrast with our tool trap. In their tasks, too little acting hurts. In ours, acting (calling a moderately priced tool) hurts and declining it wins, so the right balance between reasoning and tool calls depends on the task.

**`lawsen2025comment`**: A. Lawsen (2025). *Comment on The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity.* arXiv preprint. https://arxiv.org/abs/2506.09250. [Read: arXiv abstract page.] Argues that Shojaee et al.'s collapse partly reflects "experimental design limitations": output-token limits on Tower of Hanoi, and unsolvable River Crossing instances scored as failures. (v2 removed a Claude co-author under arXiv policy.) *Relation:* a reminder to report ceiling hits and to make sure every instance is solvable. We do both (197/200 uncapped; unique optimum checked by an exact solver).

---

## 4. Searched for and not found

- We found no paper that, on an NP-hard task, separates input description length from search-space size in a factorial design and fits a separate token exponent for each. The nearest are Hazra et al. (2025), where the two move together on 3-SAT, and Bohnet et al. (2026), where tokens are fitted only against plan length.
- We found no paper in this literature that expresses thinking tokens in units of a measured single-evaluation cost (our "equivalent manual evaluations").
- We found no paper here on a priced tool sharing one token budget with reasoning. That question belongs to the tool-use review.
- Lower-priority 2026 items seen in searches but not verified or included: NLCO, a natural-language combinatorial-optimization benchmark (arXiv:2602.02188; abstract only seen, which reports that quality degrades with instance size "even if more tokens are used for reasoning"), and several difficulty-adaptive length-control methods (CODA, DiffAdapt, AdaCtrl). They could be added if a reviewer asks for adaptive-length methods.

---

## 5. BibTeX

```bibtex
@inproceedings{snell2024scaling,
  title     = {Scaling {LLM} Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning},
  author    = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2408.03314},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2408.03314}
}

@article{deepseek2025r1,
  title   = {{DeepSeek-R1} incentivizes reasoning in {LLMs} through reinforcement learning},
  author  = {{DeepSeek-AI} and Guo, Daya and Yang, Dejian and Zhang, Haowei and Song, Junxiao and Wang, Peiyi and others},
  journal = {Nature},
  volume  = {645},
  number  = {8081},
  pages   = {633--638},
  year    = {2025},
  doi     = {10.1038/s41586-025-09422-z},
  note    = {arXiv:2501.12948}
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

@inproceedings{shojaee2025illusion,
  title     = {The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity},
  author    = {Shojaee, Parshin and Mirzadeh, Iman and Alizadeh, Keivan and Horton, Maxwell and Bengio, Samy and Farajtabar, Mehrdad},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  eprint    = {2506.06941},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2506.06941}
}

@inproceedings{lin2025zebralogic,
  title     = {{ZebraLogic}: On the Scaling Limits of {LLMs} for Logical Reasoning},
  author    = {Lin, Bill Yuchen and Le Bras, Ronan and Richardson, Kyle and Sabharwal, Ashish and Poovendran, Radha and Clark, Peter and Choi, Yejin},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025},
  eprint    = {2502.01100},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.01100}
}

@misc{hazra2025sat,
  title         = {Have Large Language Models Learned to Reason? A Characterization via 3-{SAT} Phase Transition},
  author        = {Hazra, Rishi and Venturato, Gabriele and Zuidberg Dos Martires, Pedro and De Raedt, Luc},
  year          = {2025},
  eprint        = {2504.03930},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2504.03930}
}

@inproceedings{tomlinson2026bapo,
  title     = {Reasoning about Reasoning: {BAPO} Bounds on Chain-of-Thought Token Complexity in {LLMs}},
  author    = {Tomlinson, Kiran and Schnabel, Tobias and Swaminathan, Adith and Neville, Jennifer},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {121412--121442},
  year      = {2026},
  eprint    = {2602.02909},
  archivePrefix = {arXiv},
  url       = {https://proceedings.mlr.press/v306/tomlinson26a.html}
}

@misc{laber2026scaling,
  title         = {Scaling of Capability and Efficiency at Inference Time in Large Reasoning Models},
  author        = {Laber, Moritz and Shafi, Zohair and Savcisens, Germans and Klein, Brennan and Chinazzi, Matteo and Scarpino, Samuel V. and Barab{\'a}si, Albert-L{\'a}szl{\'o} and Vespignani, Alessandro and Eliassi-Rad, Tina},
  year          = {2026},
  eprint        = {2609.27166},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Poster at the NeurIPS 2026 Workshop AXIOM: Foundations of Efficient Deep Learning},
  url           = {https://arxiv.org/abs/2609.27166}
}

@misc{bohnet2026planning,
  title         = {Analysis of Optimality of Large Language Models on Planning Problems},
  author        = {Bohnet, Bernd and Mozer, Michael C. and Swersky, Kevin and Cunningham, Wil and Parisi, Aaron and Kenealy, Kathleen and Fiedel, Noah},
  year          = {2026},
  eprint        = {2604.02910},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2604.02910}
}

@inproceedings{palod2025performative,
  title     = {Performative Thinking? The Brittle Correlation Between {CoT} Length and Problem Complexity},
  author    = {Palod, Vardhan and Valmeekam, Karthik and Stechly, Kaya and Kambhampati, Subbarao},
  booktitle = {NeurIPS 2025 First Workshop on Efficient Reasoning},
  year      = {2025},
  eprint    = {2509.07339},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2509.07339}
}

@inproceedings{chen2024overthinking,
  title     = {Do {NOT} Think That Much for 2+3=? On the Overthinking of Long Reasoning Models},
  author    = {Chen, Xingyu and Xu, Jiahao and Liang, Tian and He, Zhiwei and Pang, Jianhui and Yu, Dian and Song, Linfeng and Liu, Qiuzhi and Zhou, Mengfei and Zhang, Zhuosheng and Wang, Rui and Tu, Zhaopeng and Mi, Haitao and Yu, Dong},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  pages     = {9487--9499},
  year      = {2025},
  eprint    = {2412.21187},
  archivePrefix = {arXiv},
  url       = {https://proceedings.mlr.press/v267/chen25bx.html}
}

@misc{su2025between,
  title         = {Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and Correctness in {LLMs}},
  author        = {Su, Jinyan and Healey, Jennifer and Nakov, Preslav and Cardie, Claire},
  year          = {2025},
  eprint        = {2505.00127},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2505.00127}
}

@article{gema2025inverse,
  title   = {Inverse Scaling in Test-Time Compute},
  author  = {Gema, Aryo Pradipta and H{\"a}gele, Alexander and Chen, Runjin and Arditi, Andy and Goldman-Wetzler, Jacob and Fraser-Taliente, Kit and Sleight, Henry and Petrini, Linda and Michael, Julian and Alex, Beatrice and Minervini, Pasquale and Chen, Yanda and Benton, Joe and Perez, Ethan},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  note    = {arXiv:2507.14417},
  url     = {https://arxiv.org/abs/2507.14417}
}

@inproceedings{muennighoff2025s1,
  title     = {s1: Simple test-time scaling},
  author    = {Muennighoff, Niklas and Yang, Zitong and Shi, Weijia and Li, Xiang Lisa and Fei-Fei, Li and Hajishirzi, Hannaneh and Zettlemoyer, Luke and Liang, Percy and Cand{\`e}s, Emmanuel and Hashimoto, Tatsunori},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  pages     = {20275--20321},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.emnlp-main.1025},
  url       = {https://aclanthology.org/2025.emnlp-main.1025}
}

@inproceedings{rodionov2026reasoningshift,
  title     = {Reasoning Shift: How Context Silently Shortens {LLM} Reasoning},
  author    = {Rodionov, Gleb and Garipov, Roman and Yakushev, George},
  booktitle = {COLM 2026 Workshop on Efficient Reasoning},
  year      = {2026},
  eprint    = {2604.01161},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2604.01161}
}

@inproceedings{aggarwal2025l1,
  title     = {L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning},
  author    = {Aggarwal, Pranjal and Welleck, Sean},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2025},
  eprint    = {2503.04697},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2503.04697}
}

@inproceedings{han2024tale,
  title     = {Token-Budget-Aware {LLM} Reasoning},
  author    = {Han, Tingxu and Wang, Zhenting and Fang, Chunrong and Zhao, Shiyu and Ma, Shiqing and Chen, Zhenyu},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  pages     = {24842--24855},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.findings-acl.1274}
}

@inproceedings{ghosal2025thinking,
  title     = {Does Thinking More always Help? Mirage of Test-Time Scaling in Reasoning Models},
  author    = {Ghosal, Soumya Suvra and Chakraborty, Souradip and Reddy, Avinash and Lu, Yifu and Wang, Mengdi and Manocha, Dinesh and Huang, Furong and Ghavamzadeh, Mohammad and Bedi, Amrit Singh},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  eprint    = {2506.04210},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2506.04210}
}

@misc{wu2025whenmore,
  title         = {When More is Less: Understanding Chain-of-Thought Length in {LLMs}},
  author        = {Wu, Yuyang and Wang, Yifei and Ye, Ziyu and Du, Tianqi and Jegelka, Stefanie and Wang, Yisen},
  year          = {2025},
  eprint        = {2502.07266},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2502.07266}
}

@misc{wang2025underthinking,
  title         = {Thoughts Are All Over the Place: On the Underthinking of o1-Like {LLMs}},
  author        = {Wang, Yue and Liu, Qiuzhi and Xu, Jiahao and Liang, Tian and Chen, Xingyu and He, Zhiwei and Song, Linfeng and Yu, Dian and Li, Juntao and Zhang, Zhuosheng and Wang, Rui and Tu, Zhaopeng and Mi, Haitao and Yu, Dong},
  year          = {2025},
  eprint        = {2501.18585},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2501.18585}
}

@misc{cuadron2025danger,
  title         = {The Danger of Overthinking: Examining the Reasoning-Action Dilemma in Agentic Tasks},
  author        = {Cuadron, Alejandro and others},
  year          = {2025},
  eprint        = {2502.08235},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2502.08235}
}

@misc{lawsen2025comment,
  title         = {Comment on The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity},
  author        = {Lawsen, A.},
  year          = {2025},
  eprint        = {2506.09250},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2506.09250}
}
```
