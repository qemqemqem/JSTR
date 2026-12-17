# Related work 04: economics of tool use, tool overuse, and context pollution

Literature search done 2026-12-16 for the tool part of "How LLM Compute Scales on NP-Hard Joint Selection".
Every entry below was checked against its arXiv, ACL Anthology, PMLR, NeurIPS, ICLR or publisher page on that date.

How the papers were read: "abstract page" means I read the listing page myself. "Full text (via fetch)" means I read the HTML full text through a fetch tool that summarises the page, and asked it for exact numbers from the text and tables. Numbers marked that way are what the tool extracted. I did not re-check them against the PDF by eye. Re-check any number before it goes into the paper.

## 1. Synthesis

(1) The tool-learning foundations (Toolformer, ReAct) assume calls are cheap and useful, while 2025–2026 work treats calls as costly and documents overuse (SMART, OTC, When2Tool), fixing it with training, rewards or probes rather than by measuring how a model responds to a price. (2) The closest prior work on price, Wu et al. (2026), sweeps a *stated* per-call dollar cost against a fixed dollar budget and finds that most models cut calls in the expected direction but unreliably, overshooting the budget; so "tool demand falls as the stated price rises" is not new, and our 72 → 13 → 2 demand curve is a steeper, cleaner instance of it on one model. (3) We found no paper that makes the price *real*, by charging uninformative tool-output tokens to the same budget that funds thinking while holding the tool's information constant, and none that reports accuracy falling and then recovering as tool price rises; that is where our result is novel. (4) It runs against the intuition behind Lin & Xu's (2025) theorem that tool access enlarges what is feasible when tool I/O is charged to the budget, but their proof assumes a constant per-call cost, which our padding breaks, so this is a practical counterexample, not a contradiction of the theorem. (5) The proposed mechanism for the middle-price arm has well-documented ingredients: budget depletion, plus degradation from input length alone, which Levy et al. (2024) and Du et al. (2025) find even when the padding is duplicate text or whitespace, and which LongFuncEval finds for long tool responses. (6) The planned matched-budget No-Tool control is therefore essential but not sufficient, because Du et al. predict the junk can hurt beyond its budget cost even when it is not "distracting". (7) The runs that called the tool and never found the optimum match "cognitive offloading" (Wang et al. 2025) and "tool-induced myopia" (Fatahi Bayat et al. 2026), though in those settings tools raised final accuracy and here they lowered it. (8) The schema effect is partly pre-empted: Zhang et al. (2026) already split the tool penalty into prompt format, a no-op-tool arm and real execution (the same design as our planned dummy-tool arm), and there the format alone *lowered* accuracy, whereas attaching our schema *raised* it at s = 2, a difference the paper should state plainly.

## 2. Papers (most relevant 15)

### A. Tool-learning foundations

**schick2023toolformer**
Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools.* NeurIPS 2023 (Main Conference Track).
URL: https://arxiv.org/abs/2302.04761 ; https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html
[read: arXiv abstract page; NeurIPS proceedings page]. The arXiv summary I got omitted Eric Hambro; the NeurIPS page lists him, so the NeurIPS list is used.
- What it shows: a model learns, self-supervised from a few demonstrations per tool, which API to call, when, with what arguments, and how to use the result. Tools include a calculator, QA system, search engines, translator and calendar. The abstract reports much better zero-shot performance on downstream tasks, often competitive with much larger models.
- Relation to us: Toolformer keeps a call only if it helps the model predict later tokens, a utility test with no notion of price. That is the assumption our protocol drops by charging each call's output to the shared budget.

**yao2023react**
Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023 (top 5%).
URL: https://arxiv.org/abs/2210.03629 ; https://iclr.cc/virtual/2023/poster/11003
[read: arXiv abstract page; ICLR 2023 virtual poster page]
- What it shows: reasoning traces are interleaved with actions such as Wikipedia API calls. This reduces hallucination and error propagation on HotpotQA and FEVER. With one or two in-context examples it beats imitation and RL baselines by 34% (ALFWorld) and 10% (WebShop) absolute success.
- Relation to us: our tool arms are a ReAct-style think/call/observe loop. The difference is that the observations count against the same token budget as the thinking, so each observation displaces reasoning.

### B. When to call: overuse, underuse, and cognitive offloading

**qian2025smart**
Cheng Qian, Emre Can Acikgoz, Hongru Wang, Xiusi Chen, Avirup Sil, Dilek Hakkani-Tür, Gokhan Tur, Heng Ji (2025). *SMART: Self-Aware Agent for Tool Overuse Mitigation.* Findings of ACL 2025, pp. 4604–4621.
URL: https://arxiv.org/abs/2502.11435 ; https://aclanthology.org/2025.findings-acl.239/
[read: arXiv abstract page; ACL Anthology BibTeX]
- What it shows: SMART defines "tool overuse" as calling tools for steps the model could solve from parametric knowledge. It builds SMART-ER, a dataset of mixed parametric and tool steps with rationales, and fine-tunes SMARTAgent. The abstract reports 24% less tool use with over 37% better performance, and about one-fifth of the tool calls on out-of-distribution GSM8K and MINTQA.
- Relation to us: SMART treats overuse as a self-knowledge failure fixed by training. We hold the model fixed and vary only price. At the middle price it still called the tool in 24 of 40 runs and none of those runs found the optimum, so the overuse appears in a model that was told the price.

**wang2025acting**
Hongru Wang, Cheng Qian, Wanjun Zhong, Xiusi Chen, Jiahao Qiu, Shijue Huang, Bowen Jin, Mengdi Wang, Kam-Fai Wong, Heng Ji (2025). *Acting Less is Reasoning More! Teaching Model to Act Efficiently* (OTC-PO, "optimal tool calls"). arXiv preprint 2504.14870.
URL: https://arxiv.org/abs/2504.14870
[read: arXiv abstract page; full text (via fetch), results tables]
- What it shows: RL rewards that count only final correctness produce excessive tool calls and weaker internal reasoning, which the authors call "cognitive offloading". OTC-PO adds a tool-call term to the reward and defines "tool productivity" as correct answers per tool call. The abstract reports up to 68.3% fewer calls and up to 215.4% higher productivity at comparable accuracy. For example, Qwen2.5-7B on NQ uses 1.040 calls instead of 3.282 at EM 0.446 vs 0.449 [full text via fetch].
- Relation to us: the "cognitive offloading" label fits our observation that runs which called the evaluator stopped reading the code and never found the optimum. However, OTC's evidence that offloading weakens reasoning is a single case study, and it does not show more calls *lowering* accuracy. Our 0/33 result for runs that called the tool is more direct evidence for that.

**sun2026when2tool**
Chung-En Sun, Linbo Liu, Ge Yan, Zimo Wang, Tsui-Wei Weng (2026). *LLM Agents Already Know When to Call Tools – Even Without Reasoning.* NeurIPS 2026 (accepted, per arXiv comments). arXiv 2605.09252 (v4).
URL: https://arxiv.org/abs/2605.09252
[read: arXiv abstract page]
- What it shows: When2Tool is a benchmark of 18 environments covering three reasons a tool may be needed (computational scale, knowledge boundary, execution reliability). Prompt-only controls suppress necessary calls along with unnecessary ones, and Reason-then-Act costs disproportionate accuracy on hard tasks. Tool necessity is linearly decodable from hidden states before generation (AUROC 0.89–0.96 across six models). Probe&Prefill cuts calls by 38% with a 1.7% accuracy loss. These are v4 numbers; an earlier version reported different figures.
- Relation to us: the finding that prompt-only controls cut calls bluntly is relevant because our price signal is also prompt-only. Our model's steep cut in calls at the high price may likewise be suppressing calls without judging their value, which is consistent with it mostly declining the expensive tool before ever seeing an output.

**wu2026tocall** (closest prior work on price; read before claiming novelty)
Qinyuan Wu, Soumi Das, Mahsa Amani, Arijit Nag, Seungeon Lee, Krishna P. Gummadi, Abhilasha Ravichander, Muhammad Bilal Zafar (2026). *To Call or Not to Call: A Framework to Assess and Optimize LLM Tool Calling.* arXiv preprint 2605.00737 (v3, "under review").
URL: https://arxiv.org/abs/2605.00737
[read: arXiv abstract page; full text (via fetch), including the cost-prompt appendix]
- What it shows: a decision-theoretic frame (necessity, utility, affordability) compares a model's true need for a tool with its self-perceived need. It covers six open models plus one OpenAI model, web search and a calculator, and six tasks. Perceived need and utility are misaligned with true values, "particularly under budget constraints". Redundant calls can lower performance. For GPT-OSS-120B on factuality, 32% of instances with high no-tool scores degraded when the tool was used [full text via fetch]. In a cost sweep, the prompt states "Each tool call costs $X" against a fixed $10,000 budget, with X varied from 0 to 10,000. Most models cut calls in the expected direction as cost rises, but they systematically exceed the budget. Under implicit cost prompts (remaining calls not spelled out), all models fail to regulate usage [full text via fetch].
- Relation to us: this **partly pre-empts the demand-curve half of our result**. Price-elastic tool demand under a stated price is already reported, and their models respond less reliably than ours. It does not pre-empt the accuracy half. Their cost is a fictitious dollar figure; tool outputs do not use up thinking tokens; and they report utility gain and call counts by cost, not task accuracy as a function of price. We found no non-monotone accuracy curve in it.

**zhang2026tooltax** (pre-empts the dummy-tool control design)
Kaituo Zhang, Zhen Xiong, Mingyu Zhong, Zhimeng Jiang, Zhouyuan Yuan, Zhecheng Li, Ying Lin (2026). *Are Tools All We Need? Unveiling the Tool-Use Tax in LLM Agents.* arXiv preprint 2605.00136.
URL: https://arxiv.org/abs/2605.00136
[read: arXiv abstract page; full text (via fetch), Table 2]
- What it shows: a "Factorized Intervention Framework" decomposes the effect of tools along the chain NoTool-CoT → NoTool-FCStyle (function-calling prompt format, no tool access) → Agent-NoopTool (call protocol, outputs replaced by a no-op stub) → Agent-Full. It uses Qwen3-4B, Qwen3-32B and GPT-4.1-mini on GSM8K and HotPotQA with semantic distractors. The full tool agent trails plain CoT by 14.12–33.36 points on GSM8K (e.g., Qwen3-32B 91.40 → 75.76) and by 0.62–2.47 on HotPotQA. The format alone costs up to 12.84 points (Qwen3-32B, GSM8K), and the protocol overhead is the largest term [full text via fetch]. The authors call the net loss the "tool-use tax".
- Relation to us: **this pre-empts our planned dummy-tool arm as a design**, and it already shows "attaching tools can lower accuracy below no-tool CoT". We should cite it and reuse its decomposition. What differs: (i) at s = 2 our schema shift went the other way, with tool arms at 66–69% vs No-Tool 51% while most runs made no calls; (ii) they do not vary price or count tool output against a budget; (iii) their tool returns useful information, ours an exact score.

**fatahibayat2026proof**
Farima Fatahi Bayat, Pouya Pezeshkpour, Estevam Hruschka (2026). *From Proof to Program: Characterizing Tool-Induced Reasoning Hallucinations in Large Language Models.* ACL 2026 (Long Papers), pp. 42151–42169.
URL: https://arxiv.org/abs/2511.10899 ; https://aclanthology.org/2026.acl-long.1951/
[read: arXiv abstract page; ACL Anthology page]
- What it shows: models with a code interpreter treat tool outputs as substitutes for reasoning, which the authors call "Tool-Induced Myopia" (TIM). The benchmark is PYMATH, 1,679 competition-math problems. Tool use raises final-answer accuracy by up to 19.3 pp while reasoning quality falls; the more often a model calls tools, the less coherent its reasoning. Errors shift from arithmetic toward global reasoning failures.
- Relation to us: TIM is the closest named phenomenon to our "runs that called the tool never found the optimum, wins came from static reading of the code". The contrast is that in their setting tools *raise* final accuracy, while with a black-box evaluator on a 2^n search they lowered it.

**lin2025understanding** (theory that our result contradicts in practice)
Heng Lin, Zhongwen Xu (2025). *Understanding Tool-Integrated Reasoning.* arXiv preprint 2508.19201.
URL: https://arxiv.org/abs/2508.19201
[read: arXiv abstract page; full text Sec. 3.2.2 (via fetch)]
- What it shows: a formal argument that tool-integrated reasoning enlarges a model's empirical and feasible support. Sec. 3.2.2 defines a trajectory's cost as all tokens consumed, *including tool I/O*, within a budget B. Theorem 3.7 states that beyond some problem size the pure-text feasible support is a strict subset of the tool-integrated one. The argument is that a text simulation costs tokens in proportion to problem size while a tool call costs a constant. The budget result is purely theoretical [full text via fetch].
- Relation to us: it uses the same accounting as our Protocol B (tool I/O charged to B) and predicts that tools help under a budget. Our padding manipulation breaks its constant-cost premise: at the middle price, tool access lowered accuracy (30% → 10%). That is a counterexample to the intuition, not to the theorem, which concerns feasible support rather than what a model actually does.

### C. Budget-constrained agents

**liu2026budgetaware**
Tengxiao Liu, Zifeng Wang, Jin Miao, I-Hung Hsu, Jun Yan, Jiefeng Chen, Rujun Han, Fangyuan Xu, Yanfei Chen, Ke Jiang, Samira Daruki, Yi Liang, William Yang Wang, Tomas Pfister, Chen-Yu Lee (2026). *Budget-Aware Tool Use Enables Effective Agent Scaling.* COLM 2026 (accepted, per arXiv comments). arXiv 2511.17006.
URL: https://arxiv.org/abs/2511.17006
[read: arXiv abstract page; full text (via fetch), roughly the first 70%]
- What it shows: raising a web agent's tool-call budget alone barely helps, because the agent is not aware of its budget and stops early. For Gemini-2.5-Pro ReAct on BrowseComp, accuracy is 10.3% at budget 10 and 12.6% at budget 100, using 14.24 searches per question at budget 100. A "Budget Tracker" that prints the remaining budget after each tool response reaches 12.8% at budget 10, and BATS builds budget-aware planning and verification on top. The paper defines a unified cost of tokens plus tool calls; the budget itself caps calls, not tokens [full text via fetch].
- Relation to us: BATS finds agents *under*-use a free call budget; we find a model that is told the price cuts calls steeply as price rises. Both say that budget information in the prompt changes behaviour. Unlike BATS, our budget is in tokens and the tool's output spends it.

### D. Distraction, input length and context pollution

**shi2023distracted**
Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan, Ed H. Chi, Nathanael Schärli, Denny Zhou (2023). *Large Language Models Can Be Easily Distracted by Irrelevant Context.* ICML 2023, PMLR 202: 31210–31227.
URL: https://arxiv.org/abs/2302.00093 ; https://proceedings.mlr.press/v202/shi23a.html
[read: arXiv abstract page; PMLR page]
- What it shows: GSM-IC adds irrelevant sentences to grade-school math problems, and accuracy drops "dramatically" across prompting methods. Self-consistency and an instruction to ignore irrelevant information mitigate the drop. The abstract gives no figures.
- Relation to us: this is the classic evidence that irrelevant content harms reasoning. Our padding is less semantically distracting than GSM-IC's sentences: it is repeated boilerplate envelope lines. So length and budget effects (Levy; Du) are the more apt comparison, and distraction is the hypothesis the matched-budget control must rule in or out.

**liu2024lost**
Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang (2024). *Lost in the Middle: How Language Models Use Long Contexts.* TACL 12: 157–173.
URL: https://arxiv.org/abs/2307.03172 ; https://aclanthology.org/2024.tacl-1.9/
[read: arXiv abstract page; ACL Anthology BibTeX]
- What it shows: on multi-document QA and key-value retrieval, performance is highest when the relevant information is at the start or end of the context and drops when it is in the middle, even for long-context models.
- Relation to us: in a padded tool loop, each score sits among junk lines, and earlier scores slide into the middle of a growing context. Position effects are therefore one plausible way the padding could hurt beyond the budget it uses. We have not tested this.

**levy2024same**
Mosh Levy, Alon Jacoby, Yoav Goldberg (2024). *Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of Large Language Models.* ACL 2024 (Long Papers), pp. 15339–15353.
URL: https://arxiv.org/abs/2402.14848 ; https://aclanthology.org/2024.acl-long.818/
[read: arXiv abstract page; full text (via fetch); ACL Anthology BibTeX]
- What it shows: the same reasoning item is padded with three kinds of text (duplicates of the key paragraphs, similar paragraphs, or unrelated Books Corpus text) at different lengths and positions. Averaged over models, accuracy falls from 0.92 to 0.68 by about 3,000 tokens, and it falls with length even for duplicate padding. Chain-of-thought does not close the gap [full text via fetch].
- Relation to us: this is the closest controlled precedent for our manipulation, since it holds the task's information fixed and adds only padding. The differences are that their padding is in the input rather than a tool's output, and it is not charged to a reasoning budget. Their effect sizes at a few thousand tokens make "junk hurts beyond its budget cost" a live alternative for our Medium arm, where active runs carried about 7.7k padding tokens.

**du2025contextlength** (highly relevant to the matched-budget control)
Yufeng Du, Minyang Tian, Srikanth Ronanki, Subendhu Rongali, Sravan Babu Bodapati, Aram Galstyan, Azton Wells, Roy Schwartz, Eliu A. Huerta, Hao Peng (2025). *Context Length Alone Hurts LLM Performance Despite Perfect Retrieval.* Findings of EMNLP 2025, pp. 23281–23298.
URL: https://arxiv.org/abs/2510.05381 ; https://aclanthology.org/2025.findings-emnlp.1264/
[read: ACL Anthology abstract page]
- What it shows: across 5 LLMs on math, QA and coding, performance falls by 13.9%–85% as input length grows, even when all relevant evidence is retrieved. It still falls when the irrelevant tokens are replaced by whitespace, and when they are masked so the model attends only to relevant tokens. Asking the model to recite the evidence first helps (GPT-4o +4% on RULER).
- Relation to us: their result predicts that our uninformative padding may lower accuracy even if the model ignores it. The planned No-Tool arm with B cut to about 5.1k tokens therefore cannot by itself decide between "budget starvation" and "length harm". A further arm that pads a No-Tool prompt with the same junk at full budget would separate them.

**kate2025longfunceval**
Kiran Kate, Tejaswini Pedapati, Kinjal Basu, Yara Rizk, Vijil Chenthamarakshan, Subhajit Chaudhury, Mayank Agarwal, Ibrahim Abdelaziz (2025). *LongFuncEval: Measuring the effectiveness of long context models for function calling.* arXiv preprint 2505.10570.
URL: https://arxiv.org/abs/2505.10570
[read: arXiv abstract page; full text (via fetch), Table 7]
- What it shows: tool-calling performance degrades in three long-context settings. It drops by 7%–85% as the number of tools grows, by 7%–91% as tool-response length grows, and by 13% and 40% as multi-turn conversations lengthen. In the response-length test, responses are lengthened by merging API outputs (10K–80K tokens); the drop is 7.04% for GPT-4o and 91.30% for Mistral-large [full text via fetch].
- Relation to us: this is the most direct evidence that longer tool *responses* hurt. Their extra length is real API data rather than information-free padding, it is at 10K–80K tokens rather than our few hundred per call, and there is no price or budget framing. We found no paper that varies tool-output length while holding information exactly constant, as our arms do.

## 3. Also verified, lower priority (one line each)

- **ross2025when2call**: Ross, Mahabaleshwarkar, Suhara (2025), *When2Call: When (not) to Call Tools*, NAACL 2025, pp. 3391–3409, https://aclanthology.org/2025.naacl-long.174/ [read: ACL Anthology abstract page]. A benchmark for whether to call, ask a follow-up question or abstain; tool-calling models show "significant room for improvement". This is the standard citation for "knowing when not to call".
- **kapoor2025agents**: Kapoor, Stroebl, Siegel, Nadgir, Narayanan (2025), *AI Agents That Matter*, TMLR 2025, https://arxiv.org/abs/2407.01502 , https://openreview.net/forum?id=Zy4uFzMviZ [read: arXiv abstract page; MLAnthology TMLR entry]. Argues that agent evaluations must be cost-controlled and reported as accuracy–cost Pareto curves. It supports our choice to report accuracy at matched token budgets.
- **tam2024letme**: Tam, Wu, Tsai, Lin, Lee, Chen (2024), *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models*, EMNLP 2024 Industry Track, pp. 1218–1236, https://aclanthology.org/2024.emnlp-industry.91/ [read: ACL Anthology abstract page]. Structured-output formats (JSON/XML) degrade reasoning, and stricter formats degrade it more. It is a precedent for "the interface format changes the reasoning", and points the opposite way to our s = 2 schema gain.
- **sclar2024quantifying**: Sclar, Choi, Tsvetkov, Suhr (2024), *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design…*, ICLR 2024 (per arXiv comments), https://arxiv.org/abs/2310.11324 [read: arXiv abstract page]. Meaning-preserving format changes shift few-shot accuracy by up to 76 points (LLaMA-2-13B). It supports treating the tool-schema template as a confound that needs its own control.
- **yin2026reasoningtrap**: Yin, Sha, Cui, Meng, Li (2026), *The Reasoning Trap: How Enhancing LLM Reasoning Amplifies Tool Hallucination*, ACL 2026 Main (per arXiv comments), https://arxiv.org/abs/2510.22977 [read: arXiv abstract page]. RL-strengthened reasoning increases calls to unavailable or distractor tools. This is relevant to the dummy-tool arm, where a reasoning model may try to call a disabled tool; log such attempts.
- **cuadron2025overthinking**: Cuadron et al. (2025), *The Danger of Overthinking: Examining the Reasoning-Action Dilemma in Agentic Tasks*, arXiv 2502.08235 [read: arXiv abstract page]. On SWE-bench Verified (4,018 trajectories), reasoning models favour internal reasoning over acting, and higher "overthinking" scores go with lower success. On our task the opposite preference, reading the code rather than calling the evaluator, was the winning one.
- **lindenbauer2025complexity**: Lindenbauer, Slinko, Felder, Bogomolov, Zharov (2025), *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management*, NeurIPS 2025 DL4C workshop, arXiv 2508.21433 [read: arXiv abstract page]. Masking old observations roughly halves SWE-agent cost while matching the solve rate of LLM summarisation. It is practical evidence that past observations are mostly dead weight.
- **hong2025contextrot**: Hong, Troynikov, Huber (2025), *Context Rot: How Increasing Input Tokens Impacts LLM Performance*, Chroma technical report (not peer-reviewed), https://www.trychroma.com/research/context-rot [read: report web page]. Across 18 LLMs, performance degrades with input length even on simple tasks, and distractors compound the drop. Cite only as the source of the term "context rot".
- **lee2026diva**: Lee et al. (2026), *Not All Information Is Worth Asking For: Decision-Informed Information Seeking with LLMs*, arXiv 2610.32181 (AAAI 2027 workshop) [read: arXiv abstract page]. Across 20 LLMs, models pay for checks whose decision value does not cover their cost and keep asking after the evidence suffices. This is the opposite of rational pricing. It does not report how models respond to cost changes.
- **liu2026intent**: Liu, Tian, An, Wang, Lu, Yu, Qi (2026), *Budget-Constrained Agentic Large Language Models: Intention-Based Planning for Costly Tool Use*, arXiv 2602.11541 [read: arXiv abstract page]. Tools carry monetary prices under a hard budget (cost-augmented StableToolBench), and an inference-time planner keeps spending within budget. Here price is a planning constraint, not a manipulation of what the model sees.
- **gema2025inverse**: Gema et al. (2025), *Inverse Scaling in Test-Time Compute*, TMLR 2025, arXiv 2507.14417 [read: arXiv abstract page]. Longer reasoning lowers accuracy on tasks including counting with distractors; Claude models become more distractible as they reason longer. This is useful if reviewers ask whether more thinking tokens always help.

## Pre-emption summary (plain statement)

- **Not novel:** "tools can lower accuracy below no-tool reasoning" (Zhang et al. 2026; Wu et al. 2026). "Models overuse tools" (SMART, OTC, When2Tool, Wu et al.). "Tool demand falls when a stated price rises", which Wu et al. report as directional but unreliable. "Prompt or interface format changes reasoning" (Zhang et al. 2026; Tam et al. 2024; Sclar et al. 2024). "Padding or longer context hurts reasoning" (Levy et al. 2024; Du et al. 2025; LongFuncEval).
- **We found no paper that:**
  - prices a tool by uninformative output tokens charged to the same token budget as thinking, with the tool's information held constant;
  - reports task accuracy that is non-monotone in tool price;
  - shows that a model told the price mostly declines an expensive tool before ever seeing its output, and does better for it.

  Our search covered arXiv, ACL Anthology and Google-indexed pages up to 2026-12-16; a paper we missed could exist.
- **Direction conflicts to state in the paper:**
  - Our s = 2 schema-attachment *gain* vs Zhang et al.'s format *loss*.
  - Our middle-price *loss* vs Lin & Xu's theorem that tool access helps under a budget, which assumes constant call cost.

## BibTeX

```bibtex
@inproceedings{schick2023toolformer,
  title     = {Toolformer: Language Models Can Teach Themselves to Use Tools},
  author    = {Schick, Timo and Dwivedi-Yu, Jane and Dess{\`\i}, Roberto and Raileanu, Roberta and Lomeli, Maria and Hambro, Eric and Zettlemoyer, Luke and Cancedda, Nicola and Scialom, Thomas},
  booktitle = {Advances in Neural Information Processing Systems 36 (NeurIPS 2023)},
  year      = {2023},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html},
  note      = {arXiv:2302.04761}
}

@inproceedings{yao2023react,
  title     = {{ReAct}: Synergizing Reasoning and Acting in Language Models},
  author    = {Yao, Shunyu and Zhao, Jeffrey and Yu, Dian and Du, Nan and Shafran, Izhak and Narasimhan, Karthik and Cao, Yuan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2210.03629}
}

@inproceedings{qian2025smart,
  title     = {{SMART}: Self-Aware Agent for Tool Overuse Mitigation},
  author    = {Qian, Cheng and Acikgoz, Emre Can and Wang, Hongru and Chen, Xiusi and Sil, Avirup and Hakkani-T{\"u}r, Dilek and Tur, Gokhan and Ji, Heng},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  pages     = {4604--4621},
  year      = {2025},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.findings-acl.239},
  url       = {https://aclanthology.org/2025.findings-acl.239/}
}

@misc{wang2025acting,
  title         = {Acting Less is Reasoning More! Teaching Model to Act Efficiently},
  author        = {Wang, Hongru and Qian, Cheng and Zhong, Wanjun and Chen, Xiusi and Qiu, Jiahao and Huang, Shijue and Jin, Bowen and Wang, Mengdi and Wong, Kam-Fai and Ji, Heng},
  year          = {2025},
  eprint        = {2504.14870},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2504.14870}
}

@inproceedings{sun2026when2tool,
  title     = {{LLM} Agents Already Know When to Call Tools -- Even Without Reasoning},
  author    = {Sun, Chung-En and Liu, Linbo and Yan, Ge and Wang, Zimo and Weng, Tsui-Wei},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS 2026)},
  year      = {2026},
  note      = {Accepted per arXiv comments; arXiv:2605.09252},
  url       = {https://arxiv.org/abs/2605.09252}
}

@misc{wu2026tocall,
  title         = {To Call or Not to Call: A Framework to Assess and Optimize {LLM} Tool Calling},
  author        = {Wu, Qinyuan and Das, Soumi and Amani, Mahsa and Nag, Arijit and Lee, Seungeon and Gummadi, Krishna P. and Ravichander, Abhilasha and Zafar, Muhammad Bilal},
  year          = {2026},
  eprint        = {2605.00737},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2605.00737}
}

@misc{zhang2026tooltax,
  title         = {Are Tools All We Need? Unveiling the Tool-Use Tax in {LLM} Agents},
  author        = {Zhang, Kaituo and Xiong, Zhen and Zhong, Mingyu and Jiang, Zhimeng and Yuan, Zhouyuan and Li, Zhecheng and Lin, Ying},
  year          = {2026},
  eprint        = {2605.00136},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2605.00136}
}

@inproceedings{fatahibayat2026proof,
  title     = {From Proof to Program: Characterizing Tool-Induced Reasoning Hallucinations in Large Language Models},
  author    = {Fatahi Bayat, Farima and Pezeshkpour, Pouya and Hruschka, Estevam},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {42151--42169},
  year      = {2026},
  address   = {San Diego, California, United States},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.acl-long.1951/},
  note      = {arXiv:2511.10899}
}

@misc{lin2025understanding,
  title         = {Understanding Tool-Integrated Reasoning},
  author        = {Lin, Heng and Xu, Zhongwen},
  year          = {2025},
  eprint        = {2508.19201},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2508.19201}
}

@inproceedings{liu2026budgetaware,
  title     = {Budget-Aware Tool Use Enables Effective Agent Scaling},
  author    = {Liu, Tengxiao and Wang, Zifeng and Miao, Jin and Hsu, I-Hung and Yan, Jun and Chen, Jiefeng and Han, Rujun and Xu, Fangyuan and Chen, Yanfei and Jiang, Ke and Daruki, Samira and Liang, Yi and Wang, William Yang and Pfister, Tomas and Lee, Chen-Yu},
  booktitle = {Conference on Language Modeling (COLM 2026)},
  year      = {2026},
  note      = {Accepted per arXiv comments; arXiv:2511.17006},
  url       = {https://arxiv.org/abs/2511.17006}
}

@inproceedings{shi2023distracted,
  title     = {Large Language Models Can Be Easily Distracted by Irrelevant Context},
  author    = {Shi, Freda and Chen, Xinyun and Misra, Kanishka and Scales, Nathan and Dohan, David and Chi, Ed H. and Sch{\"a}rli, Nathanael and Zhou, Denny},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {31210--31227},
  year      = {2023},
  url       = {https://proceedings.mlr.press/v202/shi23a.html}
}

@article{liu2024lost,
  title     = {Lost in the Middle: How Language Models Use Long Contexts},
  author    = {Liu, Nelson F. and Lin, Kevin and Hewitt, John and Paranjape, Ashwin and Bevilacqua, Michele and Petroni, Fabio and Liang, Percy},
  journal   = {Transactions of the Association for Computational Linguistics},
  volume    = {12},
  pages     = {157--173},
  year      = {2024},
  publisher = {MIT Press},
  doi       = {10.1162/tacl_a_00638},
  url       = {https://aclanthology.org/2024.tacl-1.9/}
}

@inproceedings{levy2024same,
  title     = {Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of Large Language Models},
  author    = {Levy, Mosh and Jacoby, Alon and Goldberg, Yoav},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {15339--15353},
  year      = {2024},
  address   = {Bangkok, Thailand},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2024.acl-long.818},
  url       = {https://aclanthology.org/2024.acl-long.818/}
}

@inproceedings{du2025contextlength,
  title     = {Context Length Alone Hurts {LLM} Performance Despite Perfect Retrieval},
  author    = {Du, Yufeng and Tian, Minyang and Ronanki, Srikanth and Rongali, Subendhu and Bodapati, Sravan Babu and Galstyan, Aram and Wells, Azton and Schwartz, Roy and Huerta, Eliu A. and Peng, Hao},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  pages     = {23281--23298},
  year      = {2025},
  address   = {Suzhou, China},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.findings-emnlp.1264/},
  note      = {arXiv:2510.05381}
}

@misc{kate2025longfunceval,
  title         = {{LongFuncEval}: Measuring the effectiveness of long context models for function calling},
  author        = {Kate, Kiran and Pedapati, Tejaswini and Basu, Kinjal and Rizk, Yara and Chenthamarakshan, Vijil and Chaudhury, Subhajit and Agarwal, Mayank and Abdelaziz, Ibrahim},
  year          = {2025},
  eprint        = {2505.10570},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2505.10570}
}

@inproceedings{ross2025when2call,
  title     = {{When2Call}: When (not) to Call Tools},
  author    = {Ross, Hayley and Mahabaleshwarkar, Ameya Sunil and Suhara, Yoshi},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  pages     = {3391--3409},
  year      = {2025},
  address   = {Albuquerque, New Mexico},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.naacl-long.174/}
}

@article{kapoor2025agents,
  title   = {{AI} Agents That Matter},
  author  = {Kapoor, Sayash and Stroebl, Benedikt and Siegel, Zachary S. and Nadgir, Nitya and Narayanan, Arvind},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  url     = {https://openreview.net/forum?id=Zy4uFzMviZ},
  note    = {arXiv:2407.01502}
}

@inproceedings{tam2024letme,
  title     = {Let Me Speak Freely? A Study On The Impact Of Format Restrictions On Large Language Model Performance},
  author    = {Tam, Zhi Rui and Wu, Cheng-Kuang and Tsai, Yi-Lin and Lin, Chieh-Yen and Lee, Hung-yi and Chen, Yun-Nung},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  pages     = {1218--1236},
  year      = {2024},
  address   = {Miami, Florida, US},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2024.emnlp-industry.91/}
}

@inproceedings{sclar2024quantifying,
  title     = {Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting},
  author    = {Sclar, Melanie and Choi, Yejin and Tsvetkov, Yulia and Suhr, Alane},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2310.11324}
}

@inproceedings{yin2026reasoningtrap,
  title     = {The Reasoning Trap: How Enhancing {LLM} Reasoning Amplifies Tool Hallucination},
  author    = {Yin, Chenlong and Sha, Zeyang and Cui, Shiwen and Meng, Changhua and Li, Zechao},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)},
  year      = {2026},
  note      = {Accepted per arXiv comments; arXiv:2510.22977},
  url       = {https://arxiv.org/abs/2510.22977}
}

@misc{cuadron2025overthinking,
  title         = {The Danger of Overthinking: Examining the Reasoning-Action Dilemma in Agentic Tasks},
  author        = {Cuadron, Alejandro and Li, Dacheng and Ma, Wenjie and Wang, Xingyao and Wang, Yichuan and Zhuang, Siyuan and Liu, Shu and Schroeder, Luis Gaspar and Xia, Tian and Mao, Huanzhi and Thumiger, Nicholas and Desai, Aditya and Stoica, Ion and Klimovic, Ana and Neubig, Graham and Gonzalez, Joseph E.},
  year          = {2025},
  eprint        = {2502.08235},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2502.08235}
}

@misc{lindenbauer2025complexity,
  title         = {The Complexity Trap: Simple Observation Masking Is as Efficient as {LLM} Summarization for Agent Context Management},
  author        = {Lindenbauer, Tobias and Slinko, Igor and Felder, Ludwig and Bogomolov, Egor and Zharov, Yaroslav},
  year          = {2025},
  eprint        = {2508.21433},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  note          = {4th Deep Learning for Code (DL4C) workshop at NeurIPS 2025},
  url           = {https://arxiv.org/abs/2508.21433}
}

@techreport{hong2025contextrot,
  title       = {Context Rot: How Increasing Input Tokens Impacts {LLM} Performance},
  author      = {Hong, Kelly and Troynikov, Anton and Huber, Jeff},
  institution = {Chroma},
  type        = {Technical Report},
  year        = {2025},
  month       = jul,
  url         = {https://www.trychroma.com/research/context-rot}
}

@misc{lee2026diva,
  title         = {Not All Information Is Worth Asking For: Decision-Informed Information Seeking with {LLMs}},
  author        = {Lee, Seunghan and Seo, Jun and Kang, Junhyeok and Lee, Jaehoon and Han, Sangjun and Yoo, Sungdong and Kim, Minjae and Lim, Tae Yoon and Kang, Dongwan and Choi, Hwanil and Lee, Soonyoung and Ahn, Wonbin},
  year          = {2026},
  eprint        = {2610.32181},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.32181}
}

@misc{liu2026intent,
  title         = {Budget-Constrained Agentic Large Language Models: Intention-Based Planning for Costly Tool Use},
  author        = {Liu, Hanbing and Tian, Chunhao and An, Nan and Wang, Ziyuan and Lu, Pinyan and Yu, Changyuan and Qi, Qi},
  year          = {2026},
  eprint        = {2602.11541},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2602.11541}
}

@article{gema2025inverse,
  title   = {Inverse Scaling in Test-Time Compute},
  author  = {Gema, Aryo Pradipta and H{\"a}gele, Alexander and Chen, Runjin and Arditi, Andy and Goldman-Wetzler, Jacob and Fraser-Taliente, Kit and Sleight, Henry and Petrini, Linda and Michael, Julian and Alex, Beatrice and Minervini, Pasquale and Chen, Yanda and Benton, Joe and Perez, Ethan},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  note    = {arXiv:2507.14417},
  url     = {https://arxiv.org/abs/2507.14417}
}
```
