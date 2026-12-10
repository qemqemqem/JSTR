# Appendix A: Formal $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$ Framework & Proof Sketches

This appendix formalizes the **Resource-Bounded CoT-RASP** machine model referenced in Section 2 of the main text, gives explicit RASP-L constructions for the single-pass solvable regimes (Proposition 1), and provides proof sketches for Propositions 1–3.

---

## A.1 Machine Model: $\text{CoT-RASP}(L, W, T_{\max}, \varepsilon)$

Building on **RASP-L** (Zhou et al., ICLR 2024) and **C-RASP / CoT C-RASP** (Yang & Chiang, COLM 2024; Jiang et al., 2025), we define a **Resource-Bounded CoT-RASP** machine $\mathcal{M}(L, W, T_{\max}, \varepsilon)$ over token sequences $x = (x_1, \dots, x_n) \in \Sigma^n$:

1. **Single-Pass Causal RASP-L Primitive:** Each forward pass consists of $L$ layers operating on $W$-dimensional (or $O(W)$-bit-capacity) per-position residual streams $s_i^{(\ell)}$ via:
   - **Causal Pairwise Selectors:** $\text{sel}(q(s_i), k(s_j)) \in \{0, 1\}$ for $j \le i$ (or softmax-normalized attention weights over $j \le i$),
   - **Counting / Mean Aggregates:** $\text{agg}(\text{sel}, v(s))$ (computing bounded counts or averages over attended positions),
   - **Elementwise MLPs:** $s_i^{(\ell+1)} = \phi_\ell(s_i^{(\ell)}, \text{agg}_1, \dots, \text{agg}_H)$.
2. **Autoregressive CoT Iteration ($T \le T_{\max}$):** At step $t = 1, \dots, T$, $\mathcal{M}$ runs one $L$-layer causal pass over $(x_1, \dots, x_n, y_1, \dots, y_{t-1})$ and emits token $y_t$ from the final stream $s_{n+t-1}^{(L)}$, terminating with an answer in at most $T_{\max}$ generated tokens.
3. **Finite-Precision / Shortcutting Error ($\varepsilon \ge 0$):**
   - Each serialized atomic state transition incurs independent failure probability $\varepsilon \in [0, 1)$.
   - For a scalar evaluation $f(S)$ requiring $c_{\text{eval}}$ exact sequential transitions, attempting to estimate $f(S)$ in $\tau < c_{\text{eval}} / L$ CoT tokens produces a noisy estimate $\hat{f}(S) = f(S) + \eta(\tau, c_{\text{eval}})$ with variance $\sigma^2(\tau, c_{\text{eval}}) > 0$ strictly decreasing in $\tau$ and strictly increasing in $c_{\text{eval}}$.

---

## A.2 Explicit RASP-L Programs for Single-Pass Solvable Regimes (Proposition 1)

### Program A.1: Modular Subset Selection ($d = 1$, $c_{\text{depth}} = 1$) — **Depth $L = 2$**
Input tokens encode items $i \in \{1, \dots, n\}$ with scalar unary weights $w_i$ (and tie-breaking index $i$).

```python
# Layer 1: Compute exact rank of every item via causal/full pairwise counting selector
# (In causal RASP-L, append n query slots or attend over all n item tokens from answer slots)
higher_sel = select(key=w, query=w, pred=lambda k_w, q_w: k_w > q_w)
tie_sel    = select(key=(w, idx), query=(w, idx),
                    pred=lambda k, q: (k[0] == q[0]) and (k[1] < q[1]))
rank       = count(higher_sel) + count(tie_sel)          # 0-indexed exact rank in [0, n-1]

# Layer 2: Emit the k items with rank < k (one per output slot t = 0..k-1)
is_t_th    = select(key=rank, query=output_slot_t, pred=lambda r, t: r == t)
selected_t = aggregate(is_t_th, item_id)                 # Exact optimal S* with Delta_greedy = 0
```
*Complexity:* $L = 2$ layers, $W = O(\log n)$ bits per stream, $T = 0$ CoT tokens.

---

### Program A.2: Pairwise Match-2 over $\mathbb{F}_q^m$ ($k = 2$, $c = 1$) — **Depth $L = 2$**
Input tokens encode distinct board vectors $v_1, \dots, v_n \in \mathbb{F}_q^m$ with a unique pair $\{v_{i^*}, v_{j^*}\}$ satisfying $v_{i^*} + v_{j^*} \equiv \mathbf{0} \pmod q$.

```python
# Layer 1: Pairwise exact additive-inverse selector (native to O(1)-width bilinear attention)
neg_v      = elementwise(v, lambda vec: tuple((-x) % q for x in vec))
partner_sel = select(key=v, query=neg_v, pred=lambda k, q_vec: k == q_vec)
has_partner = (count(partner_sel) >= 1) and (v != neg_v)  # 1 iff token i belongs to the unique Match-2 pair
partner_id  = aggregate(partner_sel, item_id)

# Layer 2: Route the two matched tokens (has_partner == 1) to output slots 0 and 1
match_sel  = select(key=has_partner, query=1, pred=lambda hp, _: hp == 1)
# Output slot 0 reads min(matched ids); output slot 1 reads its partner_id
```
*Complexity:* $L = 2$ layers, $W = O(m \log q + \log n)$ bits, $T = 0$ CoT tokens.

---

### Program A.3: Bounded-Depth AC-3 / Unit-Propagation Zebra (`backtracks = 0`) — **Depth $L = 2D$**
Encode the $N \times M$ grid variables $u \in \mathcal{V}$ ($|\mathcal{V}| = NM$) as tokens carrying a bitmask domain $d_u^{(r)} \in \{0, 1\}^N$ initialized to $1^N$, plus clue tokens encoding binary relations $(u, v, \text{rel})$.

```python
# Initialize (Layer 0): Apply unary pos/not_pos masks directly to d_u^(0)
# Repeat for propagation rounds r = 1 .. D (2 RASP-L layers per round):

# Layer 2r - 1 (AllDifferent singleton & hidden-single elimination within each category):
same_cat_single = select(key=(cat, is_singleton(d)), query=cat,
                         pred=lambda k, q: (k[0] == q) and k[1])
taken_mask      = bitwise_or_aggregate(same_cat_single, d)   # houses claimed by other singletons
d_mid           = d & ~taken_mask if not is_singleton(d) else d

# Layer 2r (Binary clue arc-consistency: same, not_same, left_of, imm_left, next_to):
# Each variable token u attends to clue-linked neighbors v and intersects d_mid[u] with
# the relational image R(d_mid[v]) (e.g., bit-shift <<1 for imm_left, (<<1 | >>1) for next_to).
supported_mask  = bitwise_and_aggregate(clue_neighbor_sel, rel_image(d_mid_neighbor))
d_next          = d_mid & supported_mask
```
*Complexity:* Each AC-3 propagation round compiles into $2$ RASP-L layers of width $W = O(N + \log(NM))$. Thus any `backtracks = 0` Zebra puzzle solvable in $D \le L / 2$ propagation rounds is solved at $T = 0$ (and for $D > L / 2$, requires $T = \Theta(D / L)$ CoT tokens).

---

## A.3 Proof Sketches for Propositions 1–3

### Proposition 1 (Single-Pass Width & Depth Walls, $T = 0$)
- **Positive side:** Direct from Programs A.1, A.2, and A.3.
- **Width Wall ($k \ge 3$ Match-$k$, `backtracks >= 1` Zebra, frustrated $\Delta_{\text{greedy}} > 0$):**
  - *Match-$k$ ($k \ge 3$):* By reduction from $\mathsf{Match3}$ (Sanford, Hsu, & Telgarsky, NeurIPS 2023, Theorem 3), deciding whether $n$ tokens in $\mathbb{F}_q^m$ contain a triple summing to $\mathbf{0}$ requires single-layer attention capacity $H \cdot d_{\text{head}} = \Omega(n)$ via a two-party set-disjointness communication lower bound across the sequence split—generalizing immediately to $k \ge 3$ by padding $k-3$ fixed zero-sum tokens.
  - *Branching Zebra (`backtracks >= 1`):* Once AC-3 reaches a non-singleton fixed point ($|\text{unresolved}| \ge 2$), every local relational aggregate is invariant across at least two partial worlds; resolving global consistency reduces to $3$-SAT / CSP satisfiability, which lies outside $\mathsf{TC}^0$ (unless $\mathsf{NP} \subseteq \mathsf{TC}^0$) and cannot be resolved in fixed depth $L$ and width $O(\log n)$.
- **Depth Wall ($c_{\text{depth}} > L$):** For non-solvable group word problems ($S_5$, Barrington 1989; Merrill, Petty, & Sabharwal 2024; Liu et al. 2023), composing $c_{\text{depth}}$ permutations is $\mathsf{NC}^1$-complete and has no constant-depth $\mathsf{TC}^0$ shortcut (under $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1$). Similarly, non-commutative parity-dependent `osc` transforms require $\Omega(c_{\text{depth}} / L)$ serial compositions.

### Proposition 2 (Multiplicative Iso-Budget Token Law, $\varepsilon = 0$)
Suppose an iterated $\text{CoT-RASP}(L, W, T_{\max}, 0)$ machine evaluates candidates in a frustrated space where $N_{\text{eff}}$ distinct candidate subsets survive single-pass pruning, and each candidate requires evaluating $c_{\text{worlds}}$ independent input worlds of non-shortcuttable sequential depth $c_{\text{depth}}$.
1. Evaluating one world of one candidate requires at least $\lceil c_{\text{depth}} / L \rceil$ sequential forward passes (each emitting at least 1 state-checkpoint token so downstream layers can read the intermediate state).
2. Evaluating $c_{\text{worlds}}$ independent worlds whose outputs are aggregated by $\min_w f(S, w)$ cannot omit any world without losing worst-case exactness (by an adversary planting a focal-world trap on any omitted world $w^*$), multiplying per-candidate tokens by $\Theta(c_{\text{worlds}})$.
3. Without shared substructure (frustrated / non-submodular objective with $\Delta_{\text{greedy}} > 0$), each of the $N_{\text{eff}}$ unpruned candidates must be evaluated separately, giving:
   $$T^* \;=\; \Theta\!\left(N_{\text{eff}} \;\times\; c_{\text{worlds}} \;\times\; \max\!\left(1,\, \frac{c_{\text{depth}}}{L}\right)\right).$$
Holding $T^* \le T_{\max}$ yields the **rectangular-hyperbola iso-budget frontier** $N_{\text{eff}} \cdot c \approx \kappa T_{\max}$.

### Proposition 3 (Finite-Budget Cliffs & Endogenous Within-Trace Optimizer's Curse, $\varepsilon > 0$)
1. **Serial Satisfaction Cliff (Set, Zebra):** If each serialized step of a length-$T^*$ chain succeeds independently with probability $1 - \varepsilon$ (and unrecovered errors corrupt downstream state), end-to-end exact accuracy is bounded above by $(1 - \varepsilon)^{T^*} \approx \exp(-\varepsilon T^*)$, transitioning sharply around $T^* \sim 1 / \varepsilon$. At identical grid size $N \times M$, `backtracks = 0` has linear $T^* = O(D)$ whereas `backtracks >= 1` multiplies $T^*$ by the explored branch count, producing a steeper cliff at the exact same $(N, M)$.
2. **Endogenous Breadth–Depth Trade-Off & Within-Trace Optimizer's Curse:** Suppose a model evaluates $M$ candidates inside a fixed token budget $T_{\max}$, allocating $\tau = T_{\max} / M$ tokens per candidate.
   - Let $\hat{f}(S_i) = f(S_i) + \eta_i$ with $\mathrm{Var}(\eta_i) = \sigma^2(\tau, c)$ increasing as $\tau$ falls below $c / L$.
   - By Smith & Winkler (2006, Theorem 1), for $\hat{S} = \arg\max_{1 \le i \le M} \hat{f}(S_i)$, the expected post-decision surprise satisfies
     $$\mathbb{E}\!\left[\hat{f}(\hat{S}) - f(\hat{S})\right] \;>\; 0,$$
     and scales approximately as $\sigma(\tau, c)\sqrt{2 \ln M}$ for Gaussian noise.
   - Because $\tau = T_{\max} / M$ *decreases* as $M$ grows, increasing search breadth $M$ inside a fixed CoT budget **simultaneously increases both $\sqrt{2\ln M}$ and $\sigma(T_{\max}/M, c)$**, creating an inverted-U accuracy curve in $M$ and causing the model to reject an optimal $S^*$ already generated in its trace (`recall@trace >> exact_optimal`).
   - Offloading $f(S)$ to an exact oracle tool sets $\sigma(\tau, 1) = 0$ (collapsing $c \to 1$), eliminating the Optimizer's Curse whenever $S^*$ lies in the model's proposal distribution (while exposing pure proposal collapse whenever $S^*$ is never queried).
