# Related work 05: fitness landscapes, epistasis / interaction order, and hardness of subset selection

Literature search done 2026-12-16 for "How LLM Compute Scales on NP-Hard Joint Selection". Every source below was checked against a publisher, arXiv, PMLR, ACL Anthology, IJCAI, Crossref, OpenAlex, Semantic Scholar or DBLP record fetched during this search. Each item says what was actually read. Items whose full text could not be reached are marked as such, and the notes on them stay within their abstracts.

## 1. Synthesis

**What to report.** Report interaction order as the Walsh amplitude spectrum.

- We fit unweighted least squares over all 2^n subsets, and the Walsh basis is orthogonal under that uniform weighting. So our additive R² is exactly Hordijk & Stadler's B1, and our pairwise R² is B1 + B2.
- That makes 1 − additive R² Davidor's epistasis variance, normalised and computed on the full "Grand Population" with no sampling bias.
- The full spectrum B1…Bn costs nothing extra, so publish all of it rather than only the two R² values [davidor1990epistasis; hordijk1998amplitude; heckendorn1999predicting].

**A reference scale.** Kauffman's NK model gives one [kauffman1989nk].

- Neidhart et al.'s exact NK spectrum implies normalised B1 = k/(2^k − 1) and B1 + B2 = (k + k(k−1)/2)/(2^k − 1), with k = K + 1. That step is our own arithmetic from their Eq. 23 [neidhart2013exact].
- On that scale, our medians (B1 = 0.35; 33% of variance beyond pairwise) match an NK landscape with K ≈ 2–3.
- The s-sweep runs from K ≈ 2 (pairwise R² 0.84 at n=7, s=1) to K ≈ 5–6 (pairwise R² 0.28 at n=14, s=6).

**Variance by order is not itself a hardness measure.**

- Sample-based epistasis variance and fitness–distance correlation can be "completely unreliable and entirely uncorrelated" with GA performance, and they are sensitive to nonlinear rescaling of fitness [naudts2000comparison].
- Our generator uses bounded `*`, modulo tests and branch guards, so part of the high-order mass may be one global nonlinearity rather than true joint dependence. In protein data, adding a sigmoid link raised median first-order R² from 0.59 to 0.92 [park2024simplicity].
- So pair the spectrum with two kinds of check:
  - a refit after a monotone link or rank transform;
  - sign-sensitive measures that full enumeration gives for free: 1-flip local optima and local-optima networks [ochoa2008lon], fitness–distance correlation to S* [jones1995fdc], whether greedy finds S*, and the sign pattern of pairwise second differences, which is the submodularity condition [nemhauser1978analysis; das2018approximate].

**Topology matters as much as order.**

- NK optimisation is polynomial for adjacent neighbourhoods but NP-complete for random ones with K > 1, and even for K = 1 when a component need not include its own bit [wright2000complexity].
- Every pseudo-Boolean problem reduces to a quadratic one [boros2002pseudo]. So "mostly pairwise" does not mean "easy".
- Report the interaction graph's component structure too. It is also what the model's observed "independent-component decomposition" heuristic would exploit.

**Typical case versus worst case.**

- Joint selection is NP-hard in general, but our instances are draws from a generator. The phase-transition literature frames their difficulty by order parameters of that ensemble, not by worst-case class [cheeseman1991really].
- (2+p)-SAT is the closest classical template for the planned manipulation [monasson1999determining]. Mixing a fraction p of 3-clauses into 2-clauses leaves the problem NP-complete for every p > 0. Yet median search cost stays linear in N up to p = 0.4 and is exponential at p = 0.6.
- So the fixed-code-length manipulation should sweep the share of higher-order structure and look for a threshold, not only a slope.

**Closest LLM neighbour: REL [fesser2026rel].**

- What it shows: frontier-LLM accuracy falls as relational arity rises at a fixed entity count, and larger thinking budgets do not close the gap.
- It already makes the qualitative claim "accuracy degrades with interaction order at fixed size". Its biology task B2 even uses Walsh coefficients to define epistasis-structure labels.
- What we did not find: any paper that measures the Walsh spectrum of an optimisation task's own objective and tests whether *spent* thinking tokens track it.

## 2. Sources

### Core sources (12)

**[kauffman1989nk]** Stuart A. Kauffman, Edward D. Weinberger (1989). *The NK model of rugged fitness landscapes and its application to maturation of the immune response.* Journal of Theoretical Biology 141(2):211–245. https://doi.org/10.1016/S0022-5193(89)80019-0

- **Read:** abstract (Europe PMC / PubMed record 2632988); bibliographic record (Crossref).
- **What it shows:**
  - Introduces the NK family of landscapes. As K rises, the landscape goes from a single-peaked "Fujiyama" landscape to a multi-peaked "badlands" landscape.
  - Adaptive walks to local optima get shorter as K rises.
  - The authors tune K (to about 40) so that walk lengths match the 6–8 mutational steps seen in antibody maturation.
- **Relation to us:**
  - K is the canonical "interaction order" knob: each contribution depends on K+1 bits, so the Walsh support stops at order K+1 (see neidhart2013exact).
  - Our planned manipulation at fixed code length is an NK-style design. NK gives a reference scale for quoting our measured spectra.

**[davidor1990epistasis]** Yuval Davidor (1990). *Epistasis Variance: Suitability of a Representation to Genetic Algorithms.* Complex Systems 4(4):369–383. https://www.complex-systems.com/abstracts/v04_i04_a01/ (PDF: https://content.wolfram.com/sites/13/2018/02/04-4-1.pdf). A companion paper, *Epistasis Variance: A Viewpoint on GA-Hardness*, appeared in Foundations of Genetic Algorithms (1991), pp. 23–35, doi:10.1016/B978-0-08-050684-5.50005-7; for it we checked only the Crossref and Semantic Scholar records.

- **Read:** full text (Complex Systems PDF).
- **What it shows:**
  - Defines epistasis as the gap between actual fitness and a "linear assumption" that rebuilds fitness as a sum of per-allele values. The epistasis variance is the fitness variance minus this "genic" (additive) variance.
  - Argues that "both too much and too little nonlinearity" hurt GA efficiency.
  - Shows that estimating the measure from a sample, rather than from the full "Grand Population", adds a "parasitic" epistasis bias that can be as large as the real effect.
- **Relation to us:**
  - On the full 2^n enumeration (a balanced full-factorial design), our 1 − additive R² is Davidor's epistasis variance, normalised by total variance. Seo & Moon (GECCO 2005) make the same identification: it "corresponds to the interaction effects SS".
  - Because we enumerate every subset, we avoid the sampling bias he warns about. State this when citing.

**[hordijk1998amplitude]** Wim Hordijk, Peter F. Stadler (1998). *Amplitude Spectra of Fitness Landscapes.* Advances in Complex Systems 1(1):39–66. https://doi.org/10.1142/S0219525998000041

- **Read:** full text (authors' preprint PDF from worldwidewanderings.net); abstract and record (OpenAlex, Crossref).
- **What it shows:**
  - Splits a landscape into elementary (Fourier) components; for binary strings under mutation these are the Walsh functions. It defines the normalised amplitude B_p as the share of fitness variance in order-p components, with Σ_p B_p = 1.
  - States that "B1 measures the additive fitness contributions" and that "one might use 1 − B1 as a measure of the amount of epistasis".
  - Links the spectrum to the random-walk autocorrelation r(s) = Σ_p B_p (1 − 2p/n)^s.
  - Confirms that only the first k+1 modes are non-zero for an NK landscape with nearest-neighbour interactions.
- **Relation to us:**
  - This is the cleanest citation for our measurement. With unweighted OLS over all 2^n subsets, additive R² = B1 and pairwise R² = B1 + B2 exactly, and "variance beyond pairwise" is Σ_{p≥3} B_p.
  - We should report the whole spectrum per instance; it costs nothing extra.

**[heckendorn1999predicting]** Robert B. Heckendorn, Darrell Whitley (1999). *Predicting Epistasis from Mathematical Models.* Evolutionary Computation 7(1):69–101. https://doi.org/10.1162/evco.1999.7.1.69

- **Read:** abstract (OpenAlex); bibliographic record (Crossref). The MIT Press page returned 403, so the full text was not read.
- **What it shows:**
  - Epistasis is classically "computed exactly by Walsh coefficients or estimated by sampling".
  - The paper proves bounds on epistasis for functions written as mathematical expressions, and proposes "several new measures for epistasis".
  - It shows that some functions display "parity": with a suitable representation, all odd- or all even-index Walsh coefficients vanish, which reduces nonlinearity.
- **Relation to us:**
  - Our objectives are programs, so this is the precedent for predicting interaction order from the program text instead of by enumeration. That is what a controlled manipulation at fixed code length needs.
  - It is also a reminder that Walsh order depends on the encoding; ours is inclusion bits.

**[wright2000complexity]** Alden H. Wright, Richard K. Thompson, Jian Zhang (2000). *The computational complexity of N-K fitness functions.* IEEE Transactions on Evolutionary Computation 4(4):373–379. https://doi.org/10.1109/4235.887236

- **Read:** abstract (OpenAlex); records (Crossref, Semantic Scholar). The author order Wright, Thompson, Zhang comes from Semantic Scholar; Crossref lists the names in reverse.
- **What it shows:**
  - Adjacent-neighbourhood NK functions can be optimised in time polynomial in N.
  - The random-neighbourhood decision problem is NP-complete for K > 1 and polynomial for K = 1.
  - It becomes NP-complete even for K = 1 if component i need not depend on bit i.
  - The paper also gives a polynomial-time approximation algorithm.
- **Relation to us:**
  - Interaction order alone does not set worst-case complexity; who interacts with whom does. Even order-2 structure is NP-complete for some topologies.
  - Our functions run in ascending order and carry a state, a chain-like structure. That may make high Walsh order cheap for a solver that simulates forward. This is a hypothesis, and it could explain why thinking tokens track code length rather than interaction order.

**[boros2002pseudo]** Endre Boros, Peter L. Hammer (2002). *Pseudo-Boolean optimization.* Discrete Applied Mathematics 123(1–3):155–225. https://doi.org/10.1016/S0166-218X(01)00341-9

- **Read:** abstract (Semantic Scholar record, DBLP journals/dam/BorosH02); Crossref record. The full text was not reachable.
- **What it shows:**
  - A survey of optimising set functions written as closed algebraic expressions.
  - It covers general pseudo-Boolean optimisation and the "specially important" quadratic case, "to which every pseudo-Boolean optimization can be reduced". It also covers other special classes and approximation algorithms.
- **Relation to us:**
  - score(S) = x − |S| is a pseudo-Boolean function, and the degree of its multilinear (Walsh) expansion is our "interaction order".
  - Because every such problem reduces to a quadratic one, high pairwise R² does not mean an instance is easy. Only order 1 (fully additive) guarantees a trivial bit-by-bit solution.

**[jones1995fdc]** Terry Jones, Stephanie Forrest (1995). *Fitness Distance Correlation as a Measure of Problem Difficulty for Genetic Algorithms.* Santa Fe Institute Working Paper 95-02-022. https://econpapers.repec.org/RePEc:wop:safiwp:95-02-022

- **Read:** abstract (RePEc/EconPapers record of the SFI working paper).
- **What it shows:**
  - Introduces fitness–distance correlation (FDC) as a predictor of GA difficulty and argues that its sign and size predict GA performance on many problems with known global maxima.
  - FDC handles deceptive problems, Gray versus binary coding, and royal-road functions.
- **Relation to us:**
  - We know S* by enumeration, so the FDC between score and Hamming distance to S* is free. It measures whether the landscape points toward the optimum, which spectral order does not capture.
- **Venue note:** this paper is often cited as appearing in the ICGA-95 proceedings, but we could not verify that venue or its page numbers, so cite the working paper.

**[ochoa2008lon]** Gabriela Ochoa, Marco Tomassini, Sébastien Vérel, Christian Darabos (2008). *A study of NK landscapes' basins and local optima networks.* Proceedings of GECCO 2008, pp. 555–562. https://doi.org/10.1145/1389095.1389204 (arXiv:0810.3484)

- **Read:** abstract (Semantic Scholar / OpenAlex, arXiv-linked); Crossref record.
- **What it shows:**
  - Defines the local optima network: nodes are local maxima, and edges join maxima whose basins are adjacent. The network is extracted exhaustively on small NK instances.
  - These networks are small-worlds, with clustering well above random graphs and near-exponential degree distributions.
- **Relation to us:**
  - With n ≤ 14 we can extract exact 1-flip local optima, basin sizes and LONs for every instance.
  - These measures register sign epistasis, which decides whether local search gets trapped, and variance-by-order does not.

**[nemhauser1978analysis]** George L. Nemhauser, Laurence A. Wolsey, Marshall L. Fisher (1978). *An analysis of approximations for maximizing submodular set functions—I.* Mathematical Programming 14(1):265–294. https://doi.org/10.1007/BF01588971

- **Read:** bibliographic records (Crossref; DBLP journals/mp/NemhauserWF78 via Semantic Scholar). The main result was read as restated in the full text of das2018approximate. The Springer page itself was paywalled.
- **What it shows:**
  - The classic result: greedy selection achieves a (1 − 1/e) approximation for maximising a monotone submodular set function under a cardinality constraint (a uniform matroid).
- **Relation to us:**
  - Our score is neither monotone nor cardinality-constrained, so the guarantee does not apply directly.
  - Submodularity is a sign condition on pairwise second differences. With full enumeration we can report the share of (S, i, j) triples with diminishing returns, and whether greedy finds S*.

**[das2018approximate]** Abhimanyu Das, David Kempe (2018). *Approximate Submodularity and its Applications: Subset Selection, Sparse Approximation and Dictionary Selection.* Journal of Machine Learning Research 19(3):1–34. https://www.jmlr.org/papers/v19/16-534.html. A preliminary version appeared as [das2011submodular]: *Submodular Meets Spectral: Greedy Algorithms for Subset Selection, Sparse Approximation and Dictionary Selection*, ICML 2011, pp. 1057–1064.

- **Read:** full text (JMLR PDF); ICML 2011 record (mlanthology).
- **What it shows:**
  - Defines the submodularity ratio γ of a *monotone* set function: the minimum over disjoint L and S (|S| ≤ k) of Σ_{x∈S}[f(L∪{x}) − f(L)] divided by f(L∪S) − f(L).
  - Proves that f is submodular iff γ ≥ 1, and that greedy gives a (1 − e^(−γ)) approximation.
  - Computing γ exactly is NP-hard in general.
- **Relation to us:**
  - γ is a selection-centred measure of interaction: how far joint gains exceed the sum of singleton gains. With n ≤ 14 it can be computed exactly.
  - Our objective is not monotone, so γ would need adapting, for example by applying it to the gain term x only. Say so if it is reported.

**[cheeseman1991really]** Peter Cheeseman, Bob Kanefsky, William M. Taylor (1991). *Where the Really Hard Problems Are.* Proceedings of the 12th International Joint Conference on Artificial Intelligence (IJCAI-91), pp. 331–339. https://ijcai.org/proceedings/1991/50

- **Read:** full text (copy hosted at dcs.gla.ac.uk); abstract and page numbers (IJCAI proceedings page).
- **What it shows:**
  - For many NP-complete problems "typical cases are easy to solve". At least one "order parameter" can be defined, and hard instances cluster at its critical value, on the boundary between under- and over-constrained problems.
  - At that boundary, many "almost solutions", separated by high "energy barriers", make search algorithms thrash.
- **Relation to us:**
  - Joint selection's NP-hardness says little about the typical instances our generator draws. The paper needs an ensemble-level order parameter, and interaction order is a candidate.
  - "Almost solutions" (near-optimal subsets far from S* in Hamming distance) can be counted exactly in our data.

**[monasson1999determining]** Rémi Monasson, Riccardo Zecchina, Scott Kirkpatrick, Bart Selman, Lidror Troyansky (1999). *Determining computational complexity from characteristic 'phase transitions'.* Nature 400(6740):133–137. https://doi.org/10.1038/22055

- **Read:** full text (copy hosted on Selman's Cornell page); Crossref record.
- **What it shows:**
  - Introduces (2+p)-SAT: random formulas in which a fraction p of clauses have 3 literals and 1−p have 2. The problem is NP-complete for any p > 0, yet "the typical-case complexity need not be" exponential.
  - Median Davis–Putnam cost at the hardest ratio "scales linearly with N for p = 0 through 0.4, and exponentially … for p = 0.6".
  - This matches a switch from a continuous to a discontinuous transition at p0, which lies between 0.4 and 0.416.
- **Relation to us:**
  - This is the closest classical template for manipulating interaction order directly: dial the *share* of higher-order constraints at fixed size and look for a threshold in typical cost.
  - It shows that a problem's worst-case class and its typical-case scaling can come apart as interaction order is mixed in.

### Closest LLM neighbours (2024–2026) and pre-emption check

**[fesser2026rel]** Lukas Fesser, Yasha Ektefaie, Ada Fang, Sham M. Kakade, Marinka Zitnik (2026). *Evaluating Relational Reasoning in LLMs with REL.* Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306:30936–30967. https://proceedings.mlr.press/v306/fesser26a.html (arXiv:2604.12176). The ICML poster listing and an earlier version use the title "Exploring Relational Reasoning Capabilities in LLMs with REL".

- **Read:** abstract (PMLR page); most of the full text (arXiv HTML v2, both halves of the page, including Appendix A.3.2 and D.3).
- **What it shows:**
  - **Measure and benchmark.** Defines relational complexity (RC) as "the minimum number of independent entities or operands that must be simultaneously bound to apply a relation", citing Halford et al. (1998). It varies RC within algebra (Raven-style matrices and tensors), chemistry and biology while holding entity count fixed.
  - **Accuracy.** Claude Opus 4.5, Gemini 3 Pro Preview and GPT-5.2 lose accuracy as RC rises.
  - **Thinking budget.** Raising the budget from 4k to 16k tokens adds about 2–3 points on the hard algebra tasks and "does not close the gap".
  - **Task B2.** The model sees the full 2^k fitness table of k mutations and must pick a description of its interaction structure, with labels built from Walsh coefficients and RC = k. GPT-5.2 scores about 76–83% at RC 2 and about 7–16% at RC 5–6; RC 4 beats RC 3 on three datasets, so the decline is not strictly monotone.
- **Relation to us:** this is the closest neighbour.
  - **What it pre-empts:** the qualitative claim that LLM accuracy degrades with the arity of jointly bound structure at fixed size, and that more test-time budget does not rescue it. Our planned "interaction order at fixed code length" manipulation is methodologically parallel to their "RC at fixed entity count" and must cite it.
  - **What it does not pre-empt:**
    - it sets arity by design and measures accuracy under token *caps*;
    - it does not measure the interaction spectrum of the objective of an optimisation task the model must solve;
    - it does not test whether *spent* thinking tokens track that spectrum once length is controlled. That test, and our null result, are new.

**[hazra2025sat]** Rishi Hazra, Gabriele Venturato, Pedro Zuidberg Dos Martires, Luc De Raedt (2025). *Have Large Language Models Learned to Reason? A Characterization via 3-SAT Phase Transition.* arXiv:2504.03930. An earlier version, *Can Large Language Models Reason? A Characterization via 3-SAT* (arXiv:2408.07215), was a poster at the ICLR 2025 Workshop on Reasoning and Planning for LLMs. https://arxiv.org/abs/2504.03930

- **Read:** abstract page; about 94% of the full text (arXiv HTML v1); ICLR 2025 workshop listing.
- **What it shows:**
  - Tests LLMs on random 3-SAT with 3–10 variables across the clause/variable ratio α.
  - All models show an inverted easy–hard–easy accuracy curve, falling to about 10% in the hard region. DeepSeek R1 does much better.
  - R1's generated tokens "increase with α" and "remain high even in the Easy overconstrained region". R1's output tokens grow polynomially with input tokens.
- **Relation to us:**
  - The nearest precedent for reading LLM token spend against a typical-case hardness order parameter.
  - Their finding that tokens do not fall back in the easy over-constrained region is consistent in spirit with ours: spend follows input size and surface load more than structural hardness.
  - It does not measure interaction order.

**[jiang2026autonomous]** Tianze Jiang, Dayal Singh Kalra, Dhruva Karkada, Ethan Lake, Noam Levi, Boris Shigida, Sanae Lotfi, Andrey Gromov (2026). *On the science of autonomous research and discovery I.* arXiv:2612.15488 (submitted 9 Dec 2026). https://arxiv.org/abs/2612.15488

- **Read:** abstract page; first ~200k of ~404k characters of the arXiv HTML (Sections 1–3.2). The later sections and appendices were not read.
- **What it shows:**
  - Models LLM-agent "autoresearch" hill-climbing as search on NK landscapes, with K setting ruggedness and correlation length ℓ = N/(K+1).
  - Places real tasks on the NK axis from the decay of reward correlation with program distance: "both tasks are moderately smooth, like NK landscapes with K+1≈3–5". Semantic distance puts bin packing at K+1≈5–7.
  - On rugged landscapes extra agents give near-perfect speed-up; on smooth ones they give diminishing returns.
- **Relation to us:**
  - The only 2024–2026 LLM paper we found that uses NK to characterise the tasks LLMs work on.
  - It measures ruggedness through correlation length over agent-proposed programs, not through the Walsh order of a fixed objective. It does not relate thinking tokens to K, so it does not pre-empt us.
  - It is a natural citation for quoting our spectra on an NK-equivalent K scale.

**Searches with no pre-empting hit.** We ran queries on these topics:

- NK landscapes and LLM reasoning;
- epistasis or interaction order of LLM tasks;
- Walsh or Fourier degree of in-context tasks;
- pseudo-Boolean optimisation by LLMs;
- reasoning tokens against problem structure.

We found no paper that computes the additive/pairwise variance decomposition (or Walsh spectrum) of the objective of optimisation instances given to an LLM and relates thinking-token spend to it. Adjacent but non-pre-empting hits:

- *Fitness Landscape of LLM-Assisted Automated Algorithm Search* (Liu et al., arXiv:2504.19636): the landscape over LLM-generated algorithms.
- *Code World Models for Parameter Control in Evolutionary Algorithms* (arXiv:2602.22260): uses NK (n=50, K=2) as a benchmark for LLM-written controllers. We read this only through a search-result summary, so it is not cited.
- *LLM Complexity* (Wu et al., arXiv:2611.24943): area under the accuracy–token curve; no interaction structure.

### Secondary sources (verified; cite if space allows)

**[neidhart2013exact]** Johannes Neidhart, Ivan G. Szendro, Joachim Krug (2013). *Exact results for amplitude spectra of fitness landscapes.* Journal of Theoretical Biology 332:218–227. https://doi.org/10.1016/j.jtbi.2013.05.002 (arXiv:1301.1923)

- **Read:** full text (arXiv PDF).
- **What it shows:**
  - For the NK model with k = K+1, the unnormalised spectrum is B̃_q = 2^(−k)·C(k,q) (Eq. 23). It vanishes for q > k and does not depend on whether neighbourhoods are adjacent, random or block.
  - Experimental landscapes fitted with NK superpositions need pairwise and sometimes higher components.
- **Relation to us:** the spectrum normalised over orders ≥ 1 gives our NK calibration. This arithmetic is ours and should be checked before use:

  | NK K | B1 | B1 + B2 |
  |---|---|---|
  | 2 | 0.43 | 0.86 |
  | 3 | 0.27 | 0.67 |
  | 4 | 0.16 | 0.48 |
  | 5 | 0.10 | 0.33 |
  | 6 | 0.06 | 0.22 |

**[naudts2000comparison]** Bart Naudts, Leila Kallel (2000). *A comparison of predictive measures of problem difficulty in evolutionary algorithms.* IEEE Transactions on Evolutionary Computation 4(1):1–15. https://doi.org/10.1109/4235.843491

- **Read:** abstract (OpenAlex); Crossref record.
- **What it shows:**
  - Compares epistasis variance and FDC with known easy function classes, and builds a measure insensitive to nonlinear fitness scaling.
  - Shows that sample-based values "can be completely unreliable and entirely uncorrelated" with GA convergence.
- **Relation to us:**
  - The main caution against reading B1 as "hardness".
  - Motivates checking that our interaction measures survive a monotone rescaling of the score.

**[park2024simplicity]** Yeonwoo Park, Brian P. H. Metzger, Joseph W. Thornton (2024). *The simplicity of protein sequence-function relationships.* Nature Communications 15:7953. https://doi.org/10.1038/s41467-024-51895-5

- **Read:** abstract and about 80% of the main text (PMC11390738).
- **What it shows:**
  - Across 20 combinatorial mutagenesis datasets, additive plus pairwise terms with a sigmoid link explain a median of 96% (minimum 92%) of out-of-sample variance. Third-order terms add about 0.02.
  - The link alone raises median first-order R² from 0.59 to 0.92.
- **Relation to us:**
  - An external comparator: our instances (median additive R² 0.35) are far more epistatic than these biological landscapes.
  - A method warning: global nonlinearity can masquerade as high-order epistasis.

**[mitchell1992hard]** David G. Mitchell, Bart Selman, Hector J. Levesque (1992). *Hard and Easy Distributions of SAT Problems.* Proceedings of AAAI-92, pp. 459–465. https://mlanthology.org/aaai/1992/mitchell1992aaai-hard

- **Read:** bibliographic record and abstract (mlanthology). The AAAI PDF is a scanned image and was not read.
- **What it shows:** random SAT formulas are often "surprisingly easy", but a suitable distribution and parameter values make them genuinely hard.
- **Relation to us:** the standard companion citation to Cheeseman et al. for typical-case hardness of random instances.

**[halford1998relational]** Graeme S. Halford, William H. Wilson, Steven Phillips (1998). *Processing capacity defined by relational complexity: Implications for comparative, developmental, and cognitive psychology.* Behavioral and Brain Sciences 21(6):803–831. https://doi.org/10.1017/S0140525X98001769

- **Read:** abstract (OpenAlex); Crossref record.
- **What it shows:**
  - Defines processing load by the number of related dimensions processed in parallel, with a human soft limit of about one quaternary relation.
  - Larger relations are handled by "segmentation" (serial decomposition) or "conceptual chunking".
- **Relation to us:**
  - The cognitive-science root of "difficulty grows with the order of interactions held jointly", and the foundation REL builds on.
  - "Segmentation" is a natural name for the model's observed independent-component decomposition.

**[hahn2024sensitive]** Michael Hahn, Mark Rofin (2024). *Why are Sensitive Functions Hard for Transformers?* Proceedings of ACL 2024 (Volume 1: Long Papers), pp. 14973–15008. https://aclanthology.org/2024.acl-long.800/

- **Read:** abstract (ACL Anthology).
- **What it shows:** transformers whose output depends on many input positions "inhabit isolated points in parameter space". This explains a training bias toward low-sensitivity, low-degree Boolean functions and the difficulty of PARITY.
- **Relation to us:**
  - A Boolean-degree account of transformer difficulty, but about *learning* functions in training, not in-context reasoning over given code.
  - It motivates the expectation that high-order structure is costly, which our token-spend null result does not bear out at inference.

## 3. BibTeX

```bibtex
@article{kauffman1989nk,
  author  = {Kauffman, Stuart A. and Weinberger, Edward D.},
  title   = {The {NK} model of rugged fitness landscapes and its application to maturation of the immune response},
  journal = {Journal of Theoretical Biology},
  volume  = {141},
  number  = {2},
  pages   = {211--245},
  year    = {1989},
  doi     = {10.1016/S0022-5193(89)80019-0}
}

@article{davidor1990epistasis,
  author  = {Davidor, Yuval},
  title   = {Epistasis Variance: Suitability of a Representation to Genetic Algorithms},
  journal = {Complex Systems},
  volume  = {4},
  number  = {4},
  pages   = {369--383},
  year    = {1990},
  url     = {https://www.complex-systems.com/abstracts/v04_i04_a01/}
}

@incollection{davidor1991foga,
  author    = {Davidor, Yuval},
  title     = {Epistasis Variance: A Viewpoint on {GA}-Hardness},
  booktitle = {Foundations of Genetic Algorithms},
  pages     = {23--35},
  publisher = {Morgan Kaufmann},
  year      = {1991},
  doi       = {10.1016/B978-0-08-050684-5.50005-7}
}

@article{hordijk1998amplitude,
  author  = {Hordijk, Wim and Stadler, Peter F.},
  title   = {Amplitude Spectra of Fitness Landscapes},
  journal = {Advances in Complex Systems},
  volume  = {1},
  number  = {1},
  pages   = {39--66},
  year    = {1998},
  doi     = {10.1142/S0219525998000041}
}

@article{heckendorn1999predicting,
  author  = {Heckendorn, Robert B. and Whitley, Darrell},
  title   = {Predicting Epistasis from Mathematical Models},
  journal = {Evolutionary Computation},
  volume  = {7},
  number  = {1},
  pages   = {69--101},
  year    = {1999},
  doi     = {10.1162/evco.1999.7.1.69}
}

@article{wright2000complexity,
  author  = {Wright, Alden H. and Thompson, Richard K. and Zhang, Jian},
  title   = {The computational complexity of {N-K} fitness functions},
  journal = {IEEE Transactions on Evolutionary Computation},
  volume  = {4},
  number  = {4},
  pages   = {373--379},
  year    = {2000},
  doi     = {10.1109/4235.887236}
}

@article{boros2002pseudo,
  author  = {Boros, Endre and Hammer, Peter L.},
  title   = {Pseudo-{B}oolean optimization},
  journal = {Discrete Applied Mathematics},
  volume  = {123},
  number  = {1--3},
  pages   = {155--225},
  year    = {2002},
  doi     = {10.1016/S0166-218X(01)00341-9}
}

@techreport{jones1995fdc,
  author      = {Jones, Terry and Forrest, Stephanie},
  title       = {Fitness Distance Correlation as a Measure of Problem Difficulty for Genetic Algorithms},
  institution = {Santa Fe Institute},
  type        = {Working Paper},
  number      = {95-02-022},
  year        = {1995},
  url         = {https://econpapers.repec.org/RePEc:wop:safiwp:95-02-022}
}

@inproceedings{ochoa2008lon,
  author    = {Ochoa, Gabriela and Tomassini, Marco and V{\'e}rel, S{\'e}bastien and Darabos, Christian},
  title     = {A study of {NK} landscapes' basins and local optima networks},
  booktitle = {Proceedings of the 10th Annual Conference on Genetic and Evolutionary Computation (GECCO '08)},
  pages     = {555--562},
  year      = {2008},
  doi       = {10.1145/1389095.1389204}
}

@article{nemhauser1978analysis,
  author  = {Nemhauser, George L. and Wolsey, Laurence A. and Fisher, Marshall L.},
  title   = {An analysis of approximations for maximizing submodular set functions---{I}},
  journal = {Mathematical Programming},
  volume  = {14},
  number  = {1},
  pages   = {265--294},
  year    = {1978},
  doi     = {10.1007/BF01588971}
}

@article{das2018approximate,
  author  = {Das, Abhimanyu and Kempe, David},
  title   = {Approximate Submodularity and its Applications: Subset Selection, Sparse Approximation and Dictionary Selection},
  journal = {Journal of Machine Learning Research},
  volume  = {19},
  number  = {3},
  pages   = {1--34},
  year    = {2018},
  url     = {https://www.jmlr.org/papers/v19/16-534.html}
}

@inproceedings{das2011submodular,
  author    = {Das, Abhimanyu and Kempe, David},
  title     = {Submodular meets Spectral: Greedy Algorithms for Subset Selection, Sparse Approximation and Dictionary Selection},
  booktitle = {Proceedings of the 28th International Conference on Machine Learning (ICML)},
  pages     = {1057--1064},
  year      = {2011},
  url       = {https://arxiv.org/abs/1102.3975}
}

@inproceedings{cheeseman1991really,
  author    = {Cheeseman, Peter and Kanefsky, Bob and Taylor, William M.},
  title     = {Where the Really Hard Problems Are},
  booktitle = {Proceedings of the Twelfth International Joint Conference on Artificial Intelligence (IJCAI-91)},
  pages     = {331--339},
  year      = {1991},
  url       = {https://ijcai.org/proceedings/1991/50}
}

@article{monasson1999determining,
  author  = {Monasson, R{\'e}mi and Zecchina, Riccardo and Kirkpatrick, Scott and Selman, Bart and Troyansky, Lidror},
  title   = {Determining computational complexity from characteristic `phase transitions'},
  journal = {Nature},
  volume  = {400},
  number  = {6740},
  pages   = {133--137},
  year    = {1999},
  doi     = {10.1038/22055}
}

@inproceedings{fesser2026rel,
  author    = {Fesser, Lukas and Ektefaie, Yasha and Fang, Ada and Kakade, Sham M. and Zitnik, Marinka},
  title     = {Evaluating Relational Reasoning in {LLMs} with {REL}},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {30936--30967},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/fesser26a.html}
}

@misc{hazra2025sat,
  author        = {Hazra, Rishi and Venturato, Gabriele and Zuidberg Dos Martires, Pedro and De Raedt, Luc},
  title         = {Have Large Language Models Learned to Reason? {A} Characterization via 3-{SAT} Phase Transition},
  year          = {2025},
  eprint        = {2504.03930},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2504.03930}
}

@misc{jiang2026autonomous,
  author        = {Jiang, Tianze and Kalra, Dayal Singh and Karkada, Dhruva and Lake, Ethan and Levi, Noam and Shigida, Boris and Lotfi, Sanae and Gromov, Andrey},
  title         = {On the science of autonomous research and discovery {I}},
  year          = {2026},
  eprint        = {2612.15488},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.15488}
}

@article{neidhart2013exact,
  author  = {Neidhart, Johannes and Szendro, Ivan G. and Krug, Joachim},
  title   = {Exact results for amplitude spectra of fitness landscapes},
  journal = {Journal of Theoretical Biology},
  volume  = {332},
  pages   = {218--227},
  year    = {2013},
  doi     = {10.1016/j.jtbi.2013.05.002}
}

@article{naudts2000comparison,
  author  = {Naudts, Bart and Kallel, Leila},
  title   = {A comparison of predictive measures of problem difficulty in evolutionary algorithms},
  journal = {IEEE Transactions on Evolutionary Computation},
  volume  = {4},
  number  = {1},
  pages   = {1--15},
  year    = {2000},
  doi     = {10.1109/4235.843491}
}

@article{park2024simplicity,
  author  = {Park, Yeonwoo and Metzger, Brian P. H. and Thornton, Joseph W.},
  title   = {The simplicity of protein sequence-function relationships},
  journal = {Nature Communications},
  volume  = {15},
  pages   = {7953},
  year    = {2024},
  doi     = {10.1038/s41467-024-51895-5}
}

@inproceedings{mitchell1992hard,
  author    = {Mitchell, David G. and Selman, Bart and Levesque, Hector J.},
  title     = {Hard and Easy Distributions of {SAT} Problems},
  booktitle = {Proceedings of the Tenth National Conference on Artificial Intelligence (AAAI-92)},
  pages     = {459--465},
  year      = {1992},
  url       = {https://mlanthology.org/aaai/1992/mitchell1992aaai-hard}
}

@article{halford1998relational,
  author  = {Halford, Graeme S. and Wilson, William H. and Phillips, Steven},
  title   = {Processing capacity defined by relational complexity: Implications for comparative, developmental, and cognitive psychology},
  journal = {Behavioral and Brain Sciences},
  volume  = {21},
  number  = {6},
  pages   = {803--831},
  year    = {1998},
  doi     = {10.1017/S0140525X98001769}
}

@inproceedings{hahn2024sensitive,
  author    = {Hahn, Michael and Rofin, Mark},
  title     = {Why are Sensitive Functions Hard for Transformers?},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {14973--15008},
  year      = {2024},
  url       = {https://aclanthology.org/2024.acl-long.800/}
}
```
