# Related work 03: LLM reasoning about code execution and static program analysis

Literature search done 2026-12-16 for "How LLM Compute Scales on NP-Hard Joint Selection".
Every entry below was checked against its arXiv, proceedings, ACL Anthology or conference page on that date.
The "[read: ...]" tag says what was actually read. "Full text" means the arXiv HTML version, read through targeted extraction of the relevant sections, not line by line.
Numbers are quoted only where they appeared in what was read.

## 1. Synthesis

Program output prediction is a mature task. CRUXEval, LiveCodeBench's execution scenario, REval and CodeMind all ask models to hand-execute short programs. On CRUXEval-scale programs, reasoning models now score 95–98% (SX-Bench, Table 1). So our calibration result (80/80 correct when hand-executing one fixed subset) is consistent with prior work. It is a measurement baseline, not a contribution.

Several lines of work show that execution accuracy falls as executions get longer: L0-Bench (binned by trace steps), La Malfa et al. (straight-line length and loop complexity), CoRe (function length and number of conditions) and CodeGlance (execution trace length). The trace-as-chain-of-thought line (Nye et al., Execution Tuning, CWM) assumes that hand-execution cost grows with executed steps, and CWM and L0-Bench report thinking-token counts per mode or per length bin. However, we found no paper that fits thinking tokens to program size under a controlled design. We also found none that uses a per-statement execution cost as a unit for measuring search cost, as our "read-throughs" do.

The qualitative finding that models exploit code structure is partly pre-empted:

- La Malfa et al. built programs whose target depends on only a "critical path" of instructions. They report that GPT-4 and LLaMA3-70B exploit this "smart execution", skipping instructions that cannot affect the result.
- Pei et al. (invariants), CoRe (dependency analysis), AutoBug (LLM symbolic execution) and the termination study of Sultan et al. all show LLMs doing static analysis without running code.

We should therefore present our trace evidence (flags proven never set, functions collapsed to constants, parity invariants, decomposition) as the known static-analysis abilities of LLMs turning up inside an optimisation task. It is not a newly discovered behaviour.

The closest task family to ours is white-box search over source code, where the model finds an input from a program's text. Examples are Programming Puzzles (P3), DexBench's counterfactual input mutation, and CRUXEval/CodeI/O input prediction. None of these that we read controls the size of the search space or reports thinking tokens. P3 measures attempts, and DexBench reports accuracy only.

Where we appear novel is the combination of three things:

- an exponential search space (2^n) defined entirely by code;
- factorial manipulation of search-space size and code depth;
- thinking tokens that scale with the amount of code (n·s) and stay nearly flat in 2^n.

In short, static analysis stands in for enumeration, and we measure what that saves. We found no paper that reports this.

## 2. Core papers (12)

### gu2024cruxeval
- **Authors:** Alex Gu, Baptiste Rozière, Hugh Leather, Armando Solar-Lezama, Gabriel Synnaeve, Sida I. Wang (2024)
- **Title:** CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution
- **Venue:** ICML 2024 (PMLR 235: 16568–16621)
- **URL:** https://arxiv.org/abs/2401.03065 ; https://proceedings.mlr.press/v235/gu24c.html
- **[read: arXiv abstract page; PMLR proceedings page]**
- **What it shows:** CRUXEval has 800 Python functions of 3–13 lines, each with an input-output pair, posed as two tasks: output prediction (CRUXEval-O) and input prediction (CRUXEval-I). At release, GPT-4 with chain of thought reached pass@1 of 75% (input) and 81% (output), and Code Llama 34B reached 50% and 46%. Models that score well on HumanEval did not necessarily score well here.
- **Relation to ours:** Our calibration block is a CRUXEval-O-style task, but generated procedurally, with depth controlled through s. Our full task is closer to CRUXEval-I: find the subset (the "input") that maximises the output. The difference is that our input space is exponential and the target is an optimum rather than a given output.

### lamalfa2024codesim
- **Authors:** Emanuele La Malfa, Christoph Weinhuber, Orazio Torre, Fangru Lin, Samuele Marro, Anthony Cohn, Nigel Shadbolt, Michael Wooldridge (2024)
- **Title:** Code Simulation Challenges for Large Language Models
- **Venue:** arXiv preprint (v4, June 2024). A revised version is arXiv:2502.03568, "Code Simulation as a Proxy for High-order Tasks in Large Language Models" (2025).
- **URL:** https://arxiv.org/abs/2401.09074
- **[read: abstract page; full text (v4 HTML), Sections 4.1–4.5 and the appendix on token counts]**
- **What it shows:**
  - Simulation of straight-line programs degrades with code length. Weaker models fail by about 10 instructions; GPT-4 and LLaMA3-70B hold up better but still decline by 30.
  - Nested-loop accuracy falls sharply with complexity (O(n) to O(n^9)). The authors conclude models "cannot reliably simulate routines whose complexity is cubic or beyond."
  - Critical-path programs: some programs "can be solved without executing all the instructions". GPT-4 and LLaMA3-70B exploit this "smart execution".
  - Sorting: GPT-3.5-Turbo shows a "lazy execution regime" on long inputs, emitting far fewer tokens and copying the sorted answer instead of simulating.
  - The authors also propose Chain of Simulation (CoSm) prompting.
- **Relation to ours:** **This is the clearest partial pre-emption of our structure-exploitation finding.** It shows models skipping instructions that cannot affect the result, and it uses output-token counts to diagnose whether a model really simulated. Our extension is to show the same kind of shortcut at the scale of a search problem, where it turns a 2^n enumeration into roughly linear-in-code cost. It used non-reasoning models only and reports no per-statement token fit.

### sun2025l0bench
- **Authors:** Simeng Sun, Cheng-Ping Hsieh, Faisal Ladhak, Erik Arakelyan, Santiago Akle Serano, Boris Ginsburg (2025)
- **Title:** L0-Reasoning Bench: Evaluating Procedural Correctness in Language Models via Simple Program Execution
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2503.22832
- **[read: abstract page; full text (v2 HTML) via targeted extraction of Sections 3–5 and Tables 2, 7–10]**
- **What it shows:**
  - Synthetic "baby Python" functions are generated from a grammar, and models must output the full line-by-line execution trace. Examples fall into four bins with mean trace lengths of 13, 80, 164 and 246 steps.
  - Accuracy falls with steps even for reasoning models: DeepSeek-R1 scores 98.10 / 95.88 / 94.84 / 77.04 pass@1 across the four bins, and QwQ-32B goes from 95.26 to 81.99.
  - Turning thinking off cuts QwQ-32B from 86.6 to 23.3.
  - Average thought tokens are reported per model (e.g. R1-Distill-70B ≈1,365; QwQ-32B over 6K) and per split. For R1-Distill-7B they are 1,244 / 3,198 / 4,568 / 4,366, but the paper does not analyse them as a function of steps.
- **Relation to ours:** This is the nearest controlled study of hand-execution cost versus length with reasoning models. It varies trace steps systematically, as our s does, but fits no token-versus-steps law. Our calibration's linear per-statement cost fills that gap for our generator. Its accuracy drop at long traces is a warning that read-through costs may not stay linear for much longer programs.

### copet2025cwm
- **Authors:** FAIR CodeGen team: Jade Copet, Quentin Carbonneaux, Gal Cohen, et al. (2025)
- **Title:** CWM: An Open-Weights LLM for Research on Code Generation with World Models
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2510.02387
- **[read: abstract page; full text (v1 HTML) Section 7.3 "Execution trace prediction" and Table 8, plus the trace-format description]**
- **What it shows:**
  - CWM is a 32B open-weights model mid-trained on Python interpreter observation-action trajectories, so it can emit line-by-line execution traces (local variable states before and after each executed line).
  - On CRUXEval-O (Table 8, CWM), the large budget gives 94.3 pass@1 for language reasoning with chain of thought and 87.7 for full trace prediction. The small budget gives 66.6 without chain of thought and 58.1 for single trace steps.
  - Language reasoning averages 1,164 tokens, against 497 for full trace prediction; the paper notes that "language reasoning traces are significantly more verbose."
- **Relation to ours:** It shows that reasoning-model hand-execution cost can be counted per executed line. Its two modes bracket what a "read-through" costs, giving an outside reference point for our calibration's tokens-per-statement figure. It does not study execution inside a search or optimisation task.

### nye2021scratchpads
- **Authors:** Maxwell Nye, Anders Johan Andreassen, Guy Gur-Ari, Henryk Michalewski, Jacob Austin, David Bieber, David Dohan, Aitor Lewkowycz, Maarten Bosma, David Luan, Charles Sutton, Augustus Odena (2021)
- **Title:** Show Your Work: Scratchpads for Intermediate Computation with Language Models
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2112.00114
- **[read: abstract page]**
- **What it shows:** Language models struggle with unbounded multi-step computation such as executing programs in a single pass. Writing intermediate steps to a "scratchpad" substantially improves results on tasks from long addition to executing arbitrary programs.
- **Relation to ours:** This is the origin of hand-execution as chain of thought, and the reason to expect thinking tokens to scale with executed statements. Our calibration block measures that cost directly in a modern reasoning model.

### armengol2025execution
- **Authors:** Jordi Armengol-Estapé, Quentin Carbonneaux, Tianjun Zhang, Aram H. Markosyan, Volker Seeker, Chris Cummins, Melanie Kambadur, Michael F.P. O'Boyle, Sida Wang, Gabriel Synnaeve, Hugh Leather (2025)
- **Title:** What I cannot execute, I do not understand: Training and Evaluating LLMs on Program Execution Traces
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2503.05703
- **[read: abstract page]**
- **What it shows:** Execution Tuning (E.T.) trains models on real execution traces at line and instruction granularity, reaching around 80% on CRUXEval and MBPP output prediction. "Dynamic scratchpads" keep a self-contained, updated state instead of the full history, and do better on long executions of up to 14k steps.
- **Relation to ours:** The dynamic-scratchpad result shows that how a model represents state changes how cost grows with execution length. Our traces show a different compression: proving facts about the code instead of tracking state. Both reduce tokens below naive step-by-step tracing.

### xie2025core
- **Authors:** Danning Xie, Mingwei Zheng, Xuwei Liu, Jiannan Wang, Chengpeng Wang, Lin Tan, Xiangyu Zhang (2025)
- **Title:** CoRe: Benchmarking LLMs' Code Reasoning Capabilities through Static Analysis Tasks
- **Venue:** NeurIPS 2025 (listed as a spotlight poster)
- **URL:** https://arxiv.org/abs/2507.05269 ; https://neurips.cc/virtual/2025/poster/121601
- **[read: full text (v3 HTML) via targeted extraction of the results and analysis sections, first ~100k of ~230k characters; NeurIPS 2025 virtual poster page]**
- **What it shows:**
  - CoRe has 12,553 task instances from 180 programs (C/C++, Java, Python) on data dependency, control dependency and information flow, posed both as pairwise queries with traces and as "enumerate all sources" queries.
  - Reasoning models beat non-reasoning ones by 5.2–31.5%. On dependency classification, o3 scores F1 92.56 and Gemini 2.5 Pro 91.74.
  - Source enumeration remains hard: Gemini 2.5 Pro reaches 50.25% exact match.
  - Accuracy falls with longer functions, with more conditions (24.4–44.6% gaps), and with backward dependencies (up to 49.5% F1 drop).
- **Relation to ours:** This is direct evidence that reasoning models can do the dependency analysis we see in our traces, such as "flag never set" and "f_i does not affect x". It weakens any claim that static analysis by LLMs is surprising. It says nothing about using such analysis to avoid search.

### abdollahi2025demystifying
- **Authors:** Mohammad Abdollahi, Khandaker Rifah Tasnia, Soumit Kanti Saha, Jinqiu Yang, Song Wang, Hadi Hemmati (2025)
- **Title:** Demystifying Errors in LLM Reasoning Traces: An Empirical Study of Code Execution Simulation
- **Venue:** arXiv preprint
- **URL:** https://arxiv.org/abs/2512.00215
- **[read: abstract page; full text (v1 HTML) via targeted extraction of the error taxonomy and Section 5.1]**
- **What it shows:**
  - The benchmark has 427 snippets from HumanEval+ and LiveCodeBench, each with 12 inputs (regular, edge and invalid). Four reasoning LLMs reached 85–98% on execution prediction.
  - A nine-category taxonomy of reasoning-trace errors includes "Skipping Statements": jumping to the final result too early.
  - Cyclomatic complexity differed significantly between failed and successful cases, but lines of code did not (11.69 vs 10.55 LOC, p = 0.4025).
  - Tool-augmented reasoning fixed 58% of computation errors.
- **Relation to ours:** This independently confirms that reasoning models hand-execute short code near ceiling, consistent with our 80/80. It is a caution for our reading of traces: the same shortcut-taking we credit as static analysis is, in this taxonomy, a common source of error. We should check that our "collapsed to constant" steps are actually correct.

### schuster2021programming
- **Authors:** Tal Schuster, Ashwin Kalyan, Oleksandr Polozov, Adam Tauman Kalai (2021)
- **Title:** Programming Puzzles
- **Venue:** NeurIPS 2021 Datasets and Benchmarks Track
- **URL:** https://arxiv.org/abs/2106.05784
- **[read: arXiv abstract page]**
- **What it shows:** Python Programming Puzzles (P3) gives the solver the source of a verifier f, and it must find an input x such that f(x) returns True. Difficulty ranges from trivial string tasks to open problems such as factoring. Codex solved 18% of 397 test puzzles in one try and 80% with 1,000 tries, and puzzle difficulty correlated between humans and models.
- **Relation to ours:** This is the closest older task family: search over inputs where the objective is given as readable code (white-box), not as a black box to query. Our task is an optimisation version with a controlled 2^n search space. P3 measured attempts, not thinking tokens, and predates reasoning models.

### hasanov2026pathnottaken
- **Authors:** Eshgin Hasanov, Md Mahadi Hassan Sibat, Santu Karmaker, Aashish Yadavally (2026)
- **Title:** The Path Not Taken: Duality in Reasoning about Program Execution
- **Venue:** ACL 2026 (Volume 1: Long Papers, pp. 16165–16180)
- **URL:** https://aclanthology.org/2026.acl-long.735/ ; https://arxiv.org/abs/2604.20917
- **[read: arXiv abstract page; ACL Anthology listing; full text (v1 HTML) via targeted extraction of the task definitions and main results table]**
- **What it shows:**
  - DexBench has 445 paired instances. Each pairs forward prediction of statement coverage with a "counterfactual" task: mutate the input so execution reaches an uncovered branch, "through reasoning alone", without execution feedback.
  - Across 13 LLMs, joint pass@1 on CRUXEval-derived items ranges from 0.0 to 87.6 (Claude Sonnet 4), and it drops as program complexity rises (CRUXEval < HumanEval < PythonSaga).
  - Example traces show models analysing branch conditions to choose inputs. There is no token analysis.
- **Relation to ours:** This is a 2026 instance of white-box, goal-directed input search from source code, which is what our task asks at a larger scale. It shows the ability exists, but it measures accuracy only. Our contribution is the cost scaling of such search as the search space grows exponentially.

### li2025codeio
- **Authors:** Junlong Li, Daya Guo, Dejian Yang, Runxin Xu, Yu Wu, Junxian He (2025)
- **Title:** CodeI/O: Condensing Reasoning Patterns via Code Input-Output Prediction
- **Venue:** ICML 2025
- **URL:** https://arxiv.org/abs/2502.07316
- **[read: arXiv abstract page]**
- **What it shows:** Code is converted into input and output prediction tasks with natural-language chain-of-thought rationales. Training on these teaches general reasoning patterns the authors name as "logic flow planning, state-space search, decision-tree traversal, and modular decomposition", with reported gains on symbolic, scientific, logic, math and commonsense benchmarks. CodeI/O++ adds verification by re-execution and multi-turn revision.
- **Relation to ours:** Its premise is that reasoning over code inputs and outputs teaches search and decomposition skills, so code-I/O training data may give reasoning models practice on tasks close to ours. (We did not verify whether deepseek-v4.1-flash was trained on such data.) The "modular decomposition" pattern it names matches the decomposition we see in traces.

### pei2023invariants
- **Authors:** Kexin Pei, David Bieber, Kensen Shi, Charles Sutton, Pengcheng Yin (2023)
- **Title:** Can Large Language Models Reason about Program Invariants?
- **Venue:** ICML 2023 (PMLR 202: 27496–27520)
- **URL:** https://proceedings.mlr.press/v202/pei23a.html
- **[read: PMLR abstract page]**
- **What it shows:** Language models fine-tuned on code can predict program invariants statically, without executing the program. A scratchpad approach that predicts invariants one after another through the program came close to a dynamic tool with access to five execution traces.
- **Relation to ours:** This is the precedent for LLMs inferring invariants statically instead of from runs. Our traces show the same move (e.g. parity invariants, "this flag is never set") used zero-shot by a reasoning model to prune an optimisation problem.

## 3. Further verified papers (secondary; shorter notes)

| Key | Paper | Venue | Read | Relevance to us |
|---|---|---|---|---|
| jain2025livecodebench | Jain et al., "LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code" | ICLR 2025 | abstract page; ICLR proceedings page | Includes "code execution" and "test output prediction" scenarios on contamination-controlled problems. It is the standard execution-prediction suite, and our procedurally generated programs give the same kind of contamination protection. |
| chen2025reval | Chen, Pan, Hu, Li, Li, Xia, "Reasoning Runtime Behavior of a Program with LLM: How Far Are We?" (REval) | ICSE 2025 (per arXiv comment) | abstract page | Scores intermediate runtime behaviour and incremental consistency, not just final output: on average 44.4% runtime-behaviour accuracy and an IC score of 10.3 (pre-reasoning-model era). Supports checking our traces' intermediate claims, not just final answers. |
| liu2024codemind | Liu, Chen, Jabbarvand, "CodeMind: Evaluating Large Language Models for Code Reasoning" | arXiv preprint (v6, 2026) | abstract page | Execution reasoning degrades on higher-complexity code, non-trivial operators, non-primitive types and API calls. Our generator controls depth (s) but holds the operator mix fixed. |
| yan2025sxbench | Yan et al., "STEPWISE-CODEX-Bench: Evaluating Complex Multi-Function Comprehension and Fine-Grained Execution Reasoning" | arXiv preprint | abstract page; full text (Table 1, task definition) | Table 1 reports that CRUXEval is saturated for reasoning models (Gemini-2.5-Pro 98.2, o4-mini 98.0, DeepSeek-R1 97.6). Its harder task, predicting the total count of executed basic operations across multi-function code, holds o3 to 78.37% on Hard-Reasoning. Supports reporting our calibration accuracy as expected. |
| wang2026codeglance | Wang, Zhang, Han, Zhi, Deng, "CodeGlance: Understanding Code Reasoning Challenges in LLMs through Multi-Dimensional Feature Analysis" | arXiv preprint | abstract page | Identifies execution trace length, API invocation count and control-flow complexity as the code features that drive difficulty. Consistent with our choice of s (statements executed) as the depth knob. |
| chen2026checkpoint | Chen, Bucur, Ma, Zhang, Zhang, Vishwanath, Rosu, "Evaluating Exact Output and Checkpoint-State Prediction in Real Programs" | arXiv preprint; NeurIPS 2026 Workshop on AI for Verifiable Coding (per arXiv comment) | abstract page | Pairs shorter-trace and longer-trace inputs over 400 cases. Reasoning-enabled settings beat non-reasoning ones by 33.1–55.2 points. The authors note their design cannot isolate trace length, which our factorial s × n design can. |
| sultan2026halting | Sultan, Armengol-Estapé, Kesseli, Vanegue, Shahaf, Adi, O'Hearn, "LLMs versus the Halting Problem: Characterizing Program Termination Reasoning" | arXiv preprint | abstract page; full text (Appendix I token table, length analysis) | Termination is a static property. GPT-5 and Claude Sonnet-4.5 score comparably to top verification tools on SV-COMP with test-time scaling, and performance "consistently decreases with length". Tokens are reported per model only, not against length. |
| li2025autobug | Li, Meng, Duck, "Large Language Model Powered Symbolic Execution" (AutoBug) | OOPSLA 2025 (PACMPL; DOI 10.1145/3763163) | abstract page | Uses LLMs as symbolic executors via path-based decomposition, reasoning over path constraints written as code. Precedent for an LLM doing symbolic, rather than concrete, execution. |
| wei2025equibench | Wei et al., "EquiBench: Benchmarking Large Language Models' Reasoning about Program Semantics via Equivalence Checking" | arXiv preprint | abstract page | 2,400 program pairs across 19 LLMs; the best accuracies in the hardest categories are 63.8% and 76.2% against a 50% baseline, and models lean on syntactic similarity. A caution: our "function collapses to a constant" steps are equivalence judgements, which models can get wrong. |

## 4. What we did not find (stated as search results, not as facts about the field)

- We found no paper that measures reasoning or thinking tokens as a function of program size under controlled manipulation, or fits a tokens-per-statement law. L0-Bench, CWM and the termination study report token counts per bin or per model only.
- We found no paper that defines an exponential search space entirely in source code and shows reasoning-token cost nearly flat in the size of that space.
- We found no paper that normalises search-phase thinking tokens by a measured single-execution cost (our "read-throughs").
- The closest pre-emptions are La Malfa et al.'s critical-path "smart execution" (structure exploitation during simulation) and the static-analysis benchmarks (CoRe, Pei et al., termination). They establish the abilities we observe in our traces, but not their effect on search cost.

## 5. BibTeX

```bibtex
@inproceedings{gu2024cruxeval,
  title     = {{CRUXEval}: A Benchmark for Code Reasoning, Understanding and Execution},
  author    = {Gu, Alex and Rozi{\`e}re, Baptiste and Leather, Hugh and Solar-Lezama, Armando and Synnaeve, Gabriel and Wang, Sida I.},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {235},
  pages     = {16568--16621},
  year      = {2024},
  url       = {https://proceedings.mlr.press/v235/gu24c.html},
  eprint    = {2401.03065},
  archivePrefix = {arXiv}
}

@misc{lamalfa2024codesim,
  title         = {Code Simulation Challenges for Large Language Models},
  author        = {La Malfa, Emanuele and Weinhuber, Christoph and Torre, Orazio and Lin, Fangru and Marro, Samuele and Cohn, Anthony and Shadbolt, Nigel and Wooldridge, Michael},
  year          = {2024},
  eprint        = {2401.09074},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2401.09074}
}

@misc{sun2025l0bench,
  title         = {{L0-Reasoning Bench}: Evaluating Procedural Correctness in Language Models via Simple Program Execution},
  author        = {Sun, Simeng and Hsieh, Cheng-Ping and Ladhak, Faisal and Arakelyan, Erik and Akle Serano, Santiago and Ginsburg, Boris},
  year          = {2025},
  eprint        = {2503.22832},
  archivePrefix = {arXiv},
  primaryClass  = {cs.PL},
  url           = {https://arxiv.org/abs/2503.22832}
}

@misc{copet2025cwm,
  title         = {{CWM}: An Open-Weights {LLM} for Research on Code Generation with World Models},
  author        = {{FAIR CodeGen team} and Copet, Jade and Carbonneaux, Quentin and Cohen, Gal and others},
  year          = {2025},
  eprint        = {2510.02387},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2510.02387}
}

@misc{nye2021scratchpads,
  title         = {Show Your Work: Scratchpads for Intermediate Computation with Language Models},
  author        = {Nye, Maxwell and Andreassen, Anders Johan and Gur-Ari, Guy and Michalewski, Henryk and Austin, Jacob and Bieber, David and Dohan, David and Lewkowycz, Aitor and Bosma, Maarten and Luan, David and Sutton, Charles and Odena, Augustus},
  year          = {2021},
  eprint        = {2112.00114},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2112.00114}
}

@misc{armengol2025execution,
  title         = {What {I} cannot execute, {I} do not understand: Training and Evaluating {LLMs} on Program Execution Traces},
  author        = {Armengol-Estap{\'e}, Jordi and Carbonneaux, Quentin and Zhang, Tianjun and Markosyan, Aram H. and Seeker, Volker and Cummins, Chris and Kambadur, Melanie and O'Boyle, Michael F. P. and Wang, Sida and Synnaeve, Gabriel and Leather, Hugh},
  year          = {2025},
  eprint        = {2503.05703},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2503.05703}
}

@inproceedings{xie2025core,
  title     = {{CoRe}: Benchmarking {LLMs}' Code Reasoning Capabilities through Static Analysis Tasks},
  author    = {Xie, Danning and Zheng, Mingwei and Liu, Xuwei and Wang, Jiannan and Wang, Chengpeng and Tan, Lin and Zhang, Xiangyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  eprint    = {2507.05269},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2507.05269}
}

@misc{abdollahi2025demystifying,
  title         = {Demystifying Errors in {LLM} Reasoning Traces: An Empirical Study of Code Execution Simulation},
  author        = {Abdollahi, Mohammad and Tasnia, Khandaker Rifah and Saha, Soumit Kanti and Yang, Jinqiu and Wang, Song and Hemmati, Hadi},
  year          = {2025},
  eprint        = {2512.00215},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2512.00215}
}

@inproceedings{schuster2021programming,
  title     = {Programming Puzzles},
  author    = {Schuster, Tal and Kalyan, Ashwin and Polozov, Oleksandr and Kalai, Adam Tauman},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2021},
  eprint    = {2106.05784},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2106.05784}
}

@inproceedings{hasanov2026pathnottaken,
  title     = {The Path Not Taken: Duality in Reasoning about Program Execution},
  author    = {Hasanov, Eshgin and Sibat, Md Mahadi Hassan and Karmaker, Santu and Yadavally, Aashish},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {16165--16180},
  year      = {2026},
  url       = {https://aclanthology.org/2026.acl-long.735/},
  eprint    = {2604.20917},
  archivePrefix = {arXiv}
}

@inproceedings{li2025codeio,
  title     = {{CodeI/O}: Condensing Reasoning Patterns via Code Input-Output Prediction},
  author    = {Li, Junlong and Guo, Daya and Yang, Dejian and Xu, Runxin and Wu, Yu and He, Junxian},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  year      = {2025},
  eprint    = {2502.07316},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2502.07316}
}

@inproceedings{pei2023invariants,
  title     = {Can Large Language Models Reason about Program Invariants?},
  author    = {Pei, Kexin and Bieber, David and Shi, Kensen and Sutton, Charles and Yin, Pengcheng},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {27496--27520},
  year      = {2023},
  url       = {https://proceedings.mlr.press/v202/pei23a.html}
}

@inproceedings{jain2025livecodebench,
  title     = {{LiveCodeBench}: Holistic and Contamination Free Evaluation of Large Language Models for Code},
  author    = {Jain, Naman and Han, King and Gu, Alex and Li, Wen-Ding and Yan, Fanjia and Zhang, Tianjun and Wang, Sida and Solar-Lezama, Armando and Sen, Koushik and Stoica, Ion},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2403.07974},
  archivePrefix = {arXiv},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2025/hash/94074dd5a072d28ff75a76dabed43767-Abstract-Conference.html}
}

@inproceedings{chen2025reval,
  title     = {Reasoning Runtime Behavior of a Program with {LLM}: How Far Are We?},
  author    = {Chen, Junkai and Pan, Zhiyuan and Hu, Xing and Li, Zhenhao and Li, Ge and Xia, Xin},
  booktitle = {Proceedings of the 47th IEEE/ACM International Conference on Software Engineering (ICSE)},
  year      = {2025},
  eprint    = {2403.16437},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2403.16437}
}

@misc{liu2024codemind,
  title         = {{CodeMind}: Evaluating Large Language Models for Code Reasoning},
  author        = {Liu, Changshu and Chen, Yang and Jabbarvand, Reyhaneh},
  year          = {2024},
  eprint        = {2402.09664},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2402.09664}
}

@misc{yan2025sxbench,
  title         = {{STEPWISE-CODEX-Bench}: Evaluating Complex Multi-Function Comprehension and Fine-Grained Execution Reasoning},
  author        = {Yan, Kaiwen and Chang, Yuhang and Guo, Zirui and Mou, Yaling and Ming, Jiang and Sun, Jingwei},
  year          = {2025},
  eprint        = {2508.05193},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2508.05193}
}

@misc{wang2026codeglance,
  title         = {{CodeGlance}: Understanding Code Reasoning Challenges in {LLMs} through Multi-Dimensional Feature Analysis},
  author        = {Wang, Yunkun and Zhang, Xuanhe and Han, Junxiao and Zhi, Chen and Deng, Shuiguang},
  year          = {2026},
  eprint        = {2602.13962},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2602.13962}
}

@misc{chen2026checkpoint,
  title         = {Evaluating Exact Output and Checkpoint-State Prediction in Real Programs},
  author        = {Chen, Xiaohong and Bucur, David and Ma, Chenglong and Zhang, Yi and Zhang, Lingming and Vishwanath, Sriram and Rosu, Grigore},
  year          = {2026},
  eprint        = {2610.11889},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  note          = {NeurIPS 2026 Workshop on AI for Verifiable Coding},
  url           = {https://arxiv.org/abs/2610.11889}
}

@misc{sultan2026halting,
  title         = {{LLMs} versus the Halting Problem: Characterizing Program Termination Reasoning},
  author        = {Sultan, Oren and Armengol-Estap{\'e}, Jordi and Kesseli, Pascal and Vanegue, Julien and Shahaf, Dafna and Adi, Yossi and O'Hearn, Peter},
  year          = {2026},
  eprint        = {2601.18987},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2601.18987}
}

@article{li2025autobug,
  title         = {Large Language Model Powered Symbolic Execution},
  author        = {Li, Yihe and Meng, Ruijie and Duck, Gregory J.},
  journal       = {Proceedings of the ACM on Programming Languages (OOPSLA)},
  year          = {2025},
  doi           = {10.1145/3763163},
  eprint        = {2505.13452},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2505.13452}
}

@misc{wei2025equibench,
  title         = {{EquiBench}: Benchmarking Large Language Models' Reasoning about Program Semantics via Equivalence Checking},
  author        = {Wei, Anjiang and Cao, Jiannan and Li, Ran and Chen, Hongyu and Zhang, Yuhui and Wang, Ziheng and Liu, Yuan and Teixeira, Thiago S. F. X. and Yang, Diyi and Wang, Ke and Aiken, Alex},
  year          = {2025},
  eprint        = {2502.12466},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2502.12466}
}
```
