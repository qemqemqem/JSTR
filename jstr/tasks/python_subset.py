"""
Redesigned Flagship Task: Random Python Function-Subset Selection (`python_subset`).

Core design (3 orthogonal task knobs + 1 causal tool intervention):
  1. `num_items` (`n`): pool of small, deterministic Python functions f1..fn.
  2. `subset_size` (`k`): number of distinct functions chosen jointly (applied once in
     ascending index order starting from `x = 1` and `state` initialized with only the
     keys appearing in f1..fn: numeric keys -> 1, boolean keys -> False).
  3. `steps_per_func` (controlling `eval_steps_per_input`): sequential statements per
     function mixing guarded `if` blocks (no `else`), `if/else` with smaller fallback,
     modulo checks, compound multi-key `and`/`or` conditions, rare resets/swaps, and
     small multiplies — zero `for`/`while` loops and zero planted synergy templates.
  4. Causal intervention `has_eval_tool` (with `tool_call_budget`: `None` for unbounded
     or an integer cap): provides exact `eval_candidate(S)` returning `{"score": x}`.

Quality filters applied via overgeneration (all cleanly documentable):
  - Greedy fails cleanly: `seq_greedy_pct <= seq_greedy_cap` (when `filter_greedy=True`)
    and `unary_greedy_score < opt_score`.
  - Unique, non-redundant optimum: `num_opt_ties == 1`, and dropping any function from
    `S*` strictly reduces the score.
  - No dominating auto-pick: no single function appears in 100% of top-10% subsets.
  - Non-flat & bounded: `score_span >= 10` and `max(|x|) <= 100_000`.
"""

from __future__ import annotations

import ast
import itertools
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


DEFAULT_BOOL_KEYS = ("p", "q", "r")
DEFAULT_NUM_KEYS = ("a", "b")


@dataclass(frozen=True)
class GeneratedFunc:
    idx: int  # 1-based
    source: str
    used_bool_keys: Tuple[str, ...]
    used_num_keys: Tuple[str, ...]
    expected_ops_half: float
    static_ops: int

    def name(self) -> str:
        return f"f{self.idx}"


@dataclass
class SubsetExactStats:
    opt_score: int
    opt_indices: List[int]
    second_best_score: int
    min_score: int
    mean_score: float
    std_score: float
    num_subsets: int
    num_opt_ties: int
    unary_greedy_indices: List[int]
    unary_greedy_score: int
    unary_greedy_pct: float
    seq_greedy_indices: List[int]
    seq_greedy_score: int
    seq_greedy_pct: float
    num_greedy_overrides: int
    mean_executed_ops: float
    expected_ops_half: float
    live_branch_rate: float


def _count_expr_ops(node: ast.AST) -> int:
    return sum(
        1 for n in ast.walk(node) if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp))
    )


def _calc_expected_ops_half(stmts: Sequence[ast.stmt]) -> float:
    total = 0.0
    for s in stmts:
        if isinstance(s, ast.Assign):
            total += 1.0 + _count_expr_ops(s.value)
        elif isinstance(s, ast.If):
            total += 1.0 + _count_expr_ops(s.test)
            total += 0.5 * _calc_expected_ops_half(s.body)
            total += 0.5 * _calc_expected_ops_half(s.orelse)
    return total


def _count_static_ops(func_def: ast.FunctionDef) -> int:
    return sum(
        1
        for n in ast.walk(func_def)
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.If, ast.Assign))
    )


def run_func_ast_with_ops(
    func_def: ast.FunctionDef,
    x: int,
    state: Dict[str, Any],
    branch_hits: Optional[Set[Tuple[int, str]]] = None,
    fn_idx: int = 0,
) -> Tuple[int, Dict[str, Any], int]:
    """
    Exact lightweight AST evaluator returning `(x, state, executed_ops)`.
    Skips untaken `if`/`else` branches so `executed_ops` equals true runtime ops.
    """
    env: Dict[str, Any] = {"x": x, "state": state}
    ops = 0

    def eval_expr(node: ast.AST) -> Any:
        nonlocal ops
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Subscript):
            return eval_expr(node.value)[eval_expr(node.slice)]
        if isinstance(node, ast.UnaryOp):
            ops += 1
            v = eval_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return not v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError(f"Unsupported unary op: {node.op}")
        if isinstance(node, ast.BinOp):
            ops += 1
            l_val = eval_expr(node.left)
            r_val = eval_expr(node.right)
            if isinstance(node.op, ast.Add):
                return l_val + r_val
            if isinstance(node.op, ast.Sub):
                return l_val - r_val
            if isinstance(node.op, ast.Mult):
                return l_val * r_val
            if isinstance(node.op, ast.Mod):
                return l_val % r_val
            raise ValueError(f"Unsupported binary op: {node.op}")
        if isinstance(node, ast.BoolOp):
            ops += 1
            if isinstance(node.op, ast.And):
                for val_node in node.values:
                    if not eval_expr(val_node):
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for val_node in node.values:
                    if eval_expr(val_node):
                        return True
                return False
            raise ValueError(f"Unsupported bool op: {node.op}")
        if isinstance(node, ast.Compare):
            ops += 1
            left = eval_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = eval_expr(comp)
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                else:
                    raise ValueError(f"Unsupported compare op: {op}")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Tuple):
            return tuple(eval_expr(e) for e in node.elts)
        raise ValueError(f"Unsupported AST expression: {type(node)}")

    def exec_stmts(stmts: Sequence[ast.stmt]) -> Optional[Tuple[int, Dict[str, Any]]]:
        nonlocal ops
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                ops += 1
                val = eval_expr(stmt.value)
                tgt = stmt.targets[0]
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
                elif isinstance(tgt, ast.Subscript):
                    eval_expr(tgt.value)[eval_expr(tgt.slice)] = val
            elif isinstance(stmt, ast.If):
                ops += 1
                cond = bool(eval_expr(stmt.test))
                if branch_hits is not None:
                    branch_hits.add((fn_idx * 100 + stmt.lineno, "T" if cond else "F"))
                res = exec_stmts(stmt.body if cond else stmt.orelse)
                if res is not None:
                    return res
            elif isinstance(stmt, ast.Return):
                val = eval_expr(stmt.value)
                return int(val[0]), val[1]
        return None

    out = exec_stmts(func_def.body)
    if out is None:
        raise RuntimeError("Generated function did not return")
    return out[0], out[1], ops


def compile_func_source(idx: int, source: str) -> Callable[[int, Dict[str, Any]], Tuple[int, Dict[str, Any]]]:
    ns: Dict[str, Any] = {}
    exec(compile(source, f"<f{idx}>", "exec"), {}, ns)
    return ns[f"f{idx}"]


def _rand_action(
    rng: random.Random,
    bool_keys: Sequence[str],
    num_keys: Sequence[str],
    role: str,
    mul_used: bool,
    prev_target: Optional[str],
    forbidden_writes: Set[str],
) -> Tuple[str, bool, str, Set[str], Set[str]]:
    if role == "then":
        choices = [
            ("x_add_big", 0.22),
            ("x_sub_big", 0.14),
            ("x_add_num", 0.16),
            ("x_mul_num", 0.08),
            ("x_reset", 0.05),
            ("set_bool_true", 0.11),
            ("set_bool_false", 0.07),
            ("toggle_bool", 0.05),
            ("num_add", 0.12),
            ("swap_x_num", 0.05),
        ]
        if not mul_used:
            choices.append(("x_mul", 0.18))
    elif role == "else_fallback":
        choices = [
            ("x_sub_small", 0.28),
            ("x_add_small", 0.16),
            ("set_bool_true", 0.18),
            ("set_bool_false", 0.12),
            ("num_add_small", 0.16),
            ("x_reset", 0.05),
            ("toggle_bool", 0.05),
        ]
    else:
        choices = [
            ("x_add_small", 0.12),
            ("x_sub_small", 0.14),
            ("set_bool_true", 0.24),
            ("toggle_bool", 0.10),
            ("set_bool_false", 0.08),
            ("num_add", 0.20),
            ("num_set_from_x", 0.06),
            ("x_mod_add", 0.06),
        ]

    names = [c[0] for c in choices]
    weights = [c[1] for c in choices]

    for _ in range(20):
        kind = rng.choices(names, weights=weights, k=1)[0]
        bk = rng.choice(bool_keys)
        nk = rng.choice(num_keys)
        ub: Set[str] = set()
        un: Set[str] = set()
        is_mul = False

        if kind == "x_add_big":
            stmt, tgt = f"x = x + {rng.randint(5, 14)}", "x_addsub"
        elif kind == "x_sub_big":
            stmt, tgt = f"x = x - {rng.randint(4, 10)}", "x_addsub"
        elif kind == "x_add_small":
            stmt, tgt = f"x = x + {rng.randint(1, 3)}", "x_addsub"
        elif kind == "x_sub_small":
            stmt, tgt = f"x = x - {rng.randint(1, 4)}", "x_addsub"
        elif kind == "x_add_num":
            coef = rng.choice([1, 2])
            stmt = f'x = x + state["{nk}"]' if coef == 1 else f'x = x + state["{nk}"] * 2'
            tgt = "x"
            un.add(nk)
        elif kind == "x_mul_num":
            stmt, tgt = f'x = x * (state["{nk}"] % 4 + 1)', "x"
            un.add(nk)
            is_mul = True
        elif kind == "x_mod_add":
            m = rng.choice([3, 4, 5])
            stmt, tgt = f"x = x + (x % {m})", "x"
        elif kind == "x_mul":
            stmt, tgt = f"x = x * {rng.choice([2, 3, 4])}", "x"
            is_mul = True
        elif kind == "x_reset":
            stmt, tgt = f"x = {rng.randint(1, 3)}", "x"
        elif kind == "set_bool_true":
            stmt, tgt = f'state["{bk}"] = True', f"b_{bk}"
            ub.add(bk)
        elif kind == "set_bool_false":
            stmt, tgt = f'state["{bk}"] = False', f"b_{bk}"
            ub.add(bk)
        elif kind == "toggle_bool":
            stmt, tgt = f'state["{bk}"] = not state["{bk}"]', f"b_{bk}"
            ub.add(bk)
        elif kind == "num_add":
            stmt, tgt = f'state["{nk}"] = state["{nk}"] + {rng.randint(2, 5)}', f"n_{nk}"
            un.add(nk)
        elif kind == "num_add_small":
            stmt, tgt = f'state["{nk}"] = state["{nk}"] + {rng.randint(1, 2)}', f"n_{nk}"
            un.add(nk)
        elif kind == "num_set_from_x":
            stmt, tgt = f'state["{nk}"] = x', f"n_{nk}"
            un.add(nk)
        elif kind == "swap_x_num":
            stmt, tgt = f'x = state["{nk}"]', "x"
            un.add(nk)
        else:
            raise ValueError(kind)

        # Peephole hygiene:
        # 1) Avoid adjacent collapsible `x +/- c` or immediate overwrite of same state key
        if prev_target is not None and tgt == prev_target:
            continue
        # 2) Avoid tautological writes like `if state["p"]: state["p"] = True`
        #    or `if state["r"]: ... else: state["r"] = False`
        if stmt in forbidden_writes:
            continue
        return stmt, (mul_used or is_mul), tgt, ub, un

    # Guaranteed safe non-tautological fallback
    bk = bool_keys[0]
    return f'state["{bk}"] = not state["{bk}"]', mul_used, f"b_{bk}", {bk}, set()


def _rand_cond(
    rng: random.Random,
    bool_keys: Sequence[str],
    num_keys: Sequence[str],
    compound_prob: float,
) -> Tuple[str, Set[str], Set[str], Set[str], Set[str]]:
    """
    Returns `(cond_str, used_bool, used_num, true_implied_bools, false_implied_bools)`:
      - `true_implied_bools`: boolean keys guaranteed True inside the `then` branch
        (so setting them `= True` in `then` would be a tautological no-op).
      - `false_implied_bools`: boolean keys guaranteed False inside the `else` branch
        (so setting them `= False` in `else` would be a tautological no-op).
    Also guarantees compound `and`/`or` conditions test two *distinct* variables/keys!
    """

    def atom() -> Tuple[str, str, Set[str], Set[str], Optional[str]]:
        kind = rng.choices(
            ["bool", "num_ge", "x_mod", "x_cmp", "num_mod"],
            weights=[0.42, 0.24, 0.16, 0.10, 0.08],
            k=1,
        )[0]
        if kind == "bool":
            bk = rng.choice(bool_keys)
            return f'state["{bk}"]', f"b_{bk}", {bk}, set(), bk
        if kind == "num_ge":
            nk = rng.choice(num_keys)
            return f'state["{nk}"] >= {rng.randint(3, 6)}', f"n_{nk}", set(), {nk}, None
        if kind == "x_mod":
            m = rng.choice([2, 3, 4])
            return f"x % {m} == {rng.randint(0, m - 1)}", "var_x", set(), set(), None
        if kind == "x_cmp":
            return f"x >= {rng.randint(3, 8)}", "var_x", set(), set(), None
        nk = rng.choice(num_keys)
        return f'state["{nk}"] % 2 == 0', f"n_{nk}", set(), {nk}, None

    a1, var1, b1, n1, bk1 = atom()
    if rng.random() < compound_prob:
        for _ in range(12):
            a2, var2, b2, n2, bk2 = atom()
            if var2 != var1:
                op = rng.choice(["and", "and", "or"])
                if op == "and":
                    # Both atoms hold in `then`
                    true_imp = {k for k in (bk1, bk2) if k is not None}
                    false_imp: Set[str] = set()
                else:
                    # Both atoms are False in `else`
                    true_imp = set()
                    false_imp = {k for k in (bk1, bk2) if k is not None}
                return f"{a1} {op} {a2}", b1 | b2, n1 | n2, true_imp, false_imp

    true_imp = {bk1} if bk1 is not None else set()
    false_imp = {bk1} if bk1 is not None else set()
    return a1, b1, n1, true_imp, false_imp


def generate_random_function(
    idx: int,
    steps_per_func: int,
    bool_keys: Sequence[str] = DEFAULT_BOOL_KEYS,
    num_keys: Sequence[str] = DEFAULT_NUM_KEYS,
    compound_prob: float = 0.45,
    rng: Optional[random.Random] = None,
) -> GeneratedFunc:
    rng = rng or random.Random()
    lines = [f"def f{idx}(x, state):"]
    mul_used = False
    prev_target: Optional[str] = None
    ub: Set[str] = set()
    un: Set[str] = set()

    for _ in range(steps_per_func):
        if rng.random() < 0.70:
            cond, cb, cn, true_imp, false_imp = _rand_cond(rng, bool_keys, num_keys, compound_prob)
            ub |= cb
            un |= cn
            forbid_then = {f'state["{k}"] = True' for k in true_imp}
            forbid_else = {f'state["{k}"] = False' for k in false_imp}

            t_stmt, m1, t_tgt, tb, tn = _rand_action(
                rng, bool_keys, num_keys, "then", mul_used, None, forbid_then
            )
            ub |= tb
            un |= tn
            mul_used = mul_used or m1
            lines.append(f"    if {cond}:")
            lines.append(f"        {t_stmt}")

            if rng.random() < 0.50:
                e_stmt, m2, e_tgt, eb, en = _rand_action(
                    rng,
                    bool_keys,
                    num_keys,
                    "else_fallback",
                    mul_used,
                    None,
                    forbid_else | {t_stmt},
                )
                ub |= eb
                un |= en
                mul_used = mul_used or m2
                lines.append("    else:")
                lines.append(f"        {e_stmt}")
                prev_target = t_tgt if t_tgt == e_tgt else None
            else:
                prev_target = None
        else:
            stmt, mul_used, prev_target, sb, sn = _rand_action(
                rng, bool_keys, num_keys, "top", mul_used, prev_target, set()
            )
            ub |= sb
            un |= sn
            lines.append(f"    {stmt}")

    lines.append("    return (x, state)")
    src = "\n".join(lines)
    tree = ast.parse(src).body[0]
    assert isinstance(tree, ast.FunctionDef)
    return GeneratedFunc(
        idx=idx,
        source=src,
        used_bool_keys=tuple(sorted(ub)),
        used_num_keys=tuple(sorted(un)),
        expected_ops_half=_calc_expected_ops_half(tree.body),
        static_ops=_count_static_ops(tree),
    )


def build_init_state(funcs: Sequence[GeneratedFunc]) -> Dict[str, Any]:
    """Initialize ONLY the keys that actually appear in f1..fn (numeric -> 1, bool -> False)."""
    num_keys = sorted(set().union(*(f.used_num_keys for f in funcs)))
    bool_keys = sorted(set().union(*(f.used_bool_keys for f in funcs)))
    st: Dict[str, Any] = {k: 1 for k in num_keys}
    for k in bool_keys:
        st[k] = False
    return st


def parse_subset_indices(text: str, num_items: int, set_size: int) -> Optional[List[int]]:
    """Parse final Answer line (e.g. 'Answer: f2, f6, f9' or 'f_2, f_6, f_9')."""
    if not text:
        return None
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    search_pool = []
    for line in reversed(lines):
        if re.search(r"\banswer\b", line, re.IGNORECASE):
            search_pool.append(line)
            break
    if lines:
        search_pool.append(lines[-1])
    search_pool.append("\n".join(lines[-4:]))

    for chunk in search_pool:
        matches = re.findall(r"\bf_?(\d+)\b", chunk, re.IGNORECASE)
        seen: List[int] = []
        for m in matches:
            v = int(m)
            if 1 <= v <= num_items and v not in seen:
                seen.append(v)
        if len(seen) == set_size:
            return sorted(seen)
        if len(seen) > set_size:
            return sorted(seen[-set_size:])
    return None


class PythonSubsetTask:
    """Redesigned 3-knob + tool Python function-subset selection task."""

    def __init__(
        self,
        funcs: List[GeneratedFunc],
        subset_size: int,
        steps_per_func: int,
        init_state: Optional[Dict[str, Any]] = None,
        exact_stats: Optional[SubsetExactStats] = None,
        tool_offload: bool = False,
        tool_call_budget: Optional[int] = None,
        trap_meta: Optional[Dict[str, Any]] = None,
    ):
        self.funcs = funcs
        self.num_items = len(funcs)
        self.subset_size = subset_size
        self.steps_per_func = steps_per_func
        self.init_state = init_state if init_state is not None else build_init_state(funcs)
        self.tool_offload = tool_offload
        self.tool_call_budget = tool_call_budget
        self.trap_meta = dict(trap_meta) if trap_meta else None
        self._compiled = [compile_func_source(f.idx, f.source) for f in funcs]
        self._trees = [ast.parse(f.source).body[0] for f in funcs]
        self.exact_stats = exact_stats if exact_stats is not None else self._compute_exact_stats()

    def evaluate_subset_fast(self, indices: Sequence[int]) -> int:
        x = 1
        st = dict(self.init_state)
        for i in sorted(indices):
            x, st = self._compiled[i - 1](x, st)
        return int(x)

    def evaluate_subset_with_ops(
        self,
        indices: Sequence[int],
        branch_hits: Optional[Set[Tuple[int, str]]] = None,
    ) -> Tuple[int, int]:
        x = 1
        st = dict(self.init_state)
        total_ops = 0
        for i in sorted(indices):
            x, st, ops = run_func_ast_with_ops(
                self._trees[i - 1], x, st, branch_hits=branch_hits, fn_idx=i
            )
            total_ops += ops
        return int(x), total_ops

    def _compute_exact_stats(self, ops_sample_cap: int = 500, sample_seed: int = 0) -> SubsetExactStats:
        all_subs = list(itertools.combinations(range(1, self.num_items + 1), self.subset_size))
        scores = {s: self.evaluate_subset_fast(s) for s in all_subs}
        vals = list(scores.values())
        opt = max(vals)
        opt_subs = [s for s, v in scores.items() if v == opt]
        sorted_vals = sorted(vals, reverse=True)
        second_best = sorted_vals[1] if len(sorted_vals) > 1 else opt
        mean_sc = sum(vals) / len(vals)
        var_sc = sum((v - mean_sc) ** 2 for v in vals) / len(vals)
        std_sc = math.sqrt(var_sc)

        # Unary greedy
        solos = sorted(
            range(1, self.num_items + 1),
            key=lambda i: (self.evaluate_subset_fast((i,)), -i),
            reverse=True,
        )
        u_sub = tuple(sorted(solos[: self.subset_size]))
        u_sc = scores[u_sub]
        u_pct = sum(1 for v in vals if v <= u_sc) / len(vals)

        # Sequential greedy
        chosen: List[int] = []
        rem = list(range(1, self.num_items + 1))
        for _ in range(self.subset_size):
            best_i = max(rem, key=lambda i: (self.evaluate_subset_fast(chosen + [i]), -i))
            chosen.append(best_i)
            rem.remove(best_i)
        g_sub = tuple(sorted(chosen))
        g_sc = scores[g_sub]
        g_pct = sum(1 for v in vals if v <= g_sc) / len(vals)
        min_ov = min(self.subset_size - len(set(g_sub) & set(o)) for o in opt_subs)

        # Exact or random-sampled runtime executed_ops & live branch rate
        if len(all_subs) <= ops_sample_cap:
            ops_subs = all_subs
        else:
            ops_subs = random.Random(sample_seed).sample(all_subs, ops_sample_cap)
        bh: Set[Tuple[int, str]] = set()
        emp_ops_list = []
        half_ops_list = []
        for s in ops_subs:
            _, ops = self.evaluate_subset_with_ops(s, branch_hits=bh)
            emp_ops_list.append(ops)
            half_ops_list.append(sum(self.funcs[i - 1].expected_ops_half for i in s))
        tot_ifs = sum(sum(1 for nd in ast.walk(tr) if isinstance(nd, ast.If)) for tr in self._trees)
        live = len(bh) / (2 * tot_ifs) if tot_ifs else 1.0

        return SubsetExactStats(
            opt_score=opt,
            opt_indices=list(opt_subs[0]),
            second_best_score=second_best,
            min_score=min(vals),
            mean_score=mean_sc,
            std_score=std_sc,
            num_subsets=len(all_subs),
            num_opt_ties=len(opt_subs),
            unary_greedy_indices=list(u_sub),
            unary_greedy_score=u_sc,
            unary_greedy_pct=u_pct,
            seq_greedy_indices=list(g_sub),
            seq_greedy_score=g_sc,
            seq_greedy_pct=g_pct,
            num_greedy_overrides=min_ov,
            mean_executed_ops=sum(emp_ops_list) / len(emp_ops_list),
            expected_ops_half=sum(half_ops_list) / len(half_ops_list),
            live_branch_rate=live,
        )

    def percentile_rank(self, score: int) -> float:
        all_subs = itertools.combinations(range(1, self.num_items + 1), self.subset_size)
        vals = [self.evaluate_subset_fast(s) for s in all_subs]
        return sum(1 for v in vals if v <= score) / len(vals)

    def to_prompt(
        self,
        tool_offload: Optional[bool] = None,
        tool_call_budget: Optional[int] = None,
        think_through: bool = True,
    ) -> str:
        use_tool = self.tool_offload if tool_offload is None else tool_offload
        budget = self.tool_call_budget if tool_call_budget is None else tool_call_budget

        funcs_block = "\n\n".join(f.source for f in self.funcs)
        init_state_repr = repr(self.init_state)
        example_ans = ", ".join(f"f{i}" for i in range(1, self.subset_size + 1))

        lines = [
            f"You are given {self.num_items} deterministic Python functions that take `(x, state)` and return `(x, state)`:",
            "",
            "```python",
            funcs_block,
            "```",
            "",
            f"Given a chosen subset `S` of exactly {self.subset_size} distinct functions, its score is computed by:",
            "",
            "```python",
            "def evaluate(S):",
            "    x = 1",
            f"    state = {init_state_repr}",
            "    for fn in sorted(S):  # applied once in ascending index order",
            "        x, state = fn(x, state)",
            "    return x",
            "```",
            "",
            f"Goal: Choose exactly {self.subset_size} distinct functions to MAXIMIZE the final value of `x`.",
            "",
        ]
        if use_tool:
            if budget is None:
                lines.append(
                    f"You have access to the `eval_candidate` tool, which returns the exact final value of `x` for any subset of {self.subset_size} functions (no hard limit on tool calls). "
                    f"When ready, end your final line with:\nAnswer: {example_ans}"
                )
            else:
                lines.append(
                    f"You have access to the `eval_candidate` tool, which returns the exact final value of `x` for any subset of {self.subset_size} functions. "
                    f"You have a budget of at most {budget} tool calls—analyze the functions strategically to narrow down promising subsets before calling the tool, then end your final line with:\nAnswer: {example_ans}"
                )
        elif think_through:
            lines.append(
                f"Think carefully and trace promising subsets, then end your final line with:\nAnswer: {example_ans}"
            )
        else:
            lines.append(f"Respond with ONLY one line:\nAnswer: {example_ans}")
        return "\n".join(lines)

    def to_record(
        self,
        record_id: str,
        slice_name: str = "python_subset",
        tool_offload: Optional[bool] = None,
        tool_call_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        use_tool = self.tool_offload if tool_offload is None else tool_offload
        budget = self.tool_call_budget if tool_call_budget is None else tool_call_budget
        st = self.exact_stats
        return {
            "id": record_id,
            "task_family": "python_subset",
            "slice": slice_name,
            "question": self.to_prompt(tool_offload=use_tool, tool_call_budget=budget),
            "scoring_guide": {
                "task_family": "python_subset",
                "num_items": self.num_items,
                "subset_size": self.subset_size,
                "steps_per_func": self.steps_per_func,
                "init_state": self.init_state,
                "tool_offload": use_tool,
                "tool_call_budget": budget,
                "trap_meta": self.trap_meta,
                "funcs": [
                    {
                        "idx": f.idx,
                        "source": f.source,
                        "used_bool_keys": list(f.used_bool_keys),
                        "used_num_keys": list(f.used_num_keys),
                        "expected_ops_half": f.expected_ops_half,
                        "static_ops": f.static_ops,
                    }
                    for f in self.funcs
                ],
                "exact_stats": {
                    "opt_score": st.opt_score,
                    "opt_indices": st.opt_indices,
                    "second_best_score": st.second_best_score,
                    "min_score": st.min_score,
                    "mean_score": st.mean_score,
                    "std_score": st.std_score,
                    "num_subsets": st.num_subsets,
                    "num_opt_ties": st.num_opt_ties,
                    "unary_greedy_indices": st.unary_greedy_indices,
                    "unary_greedy_score": st.unary_greedy_score,
                    "unary_greedy_pct": st.unary_greedy_pct,
                    "seq_greedy_indices": st.seq_greedy_indices,
                    "seq_greedy_score": st.seq_greedy_score,
                    "seq_greedy_pct": st.seq_greedy_pct,
                    "num_greedy_overrides": st.num_greedy_overrides,
                    "mean_executed_ops": st.mean_executed_ops,
                    "expected_ops_half": st.expected_ops_half,
                    "live_branch_rate": st.live_branch_rate,
                },
            },
        }

    @classmethod
    def from_guide(cls, guide: Dict[str, Any]) -> "PythonSubsetTask":
        funcs = [
            GeneratedFunc(
                idx=int(f["idx"]),
                source=str(f["source"]),
                used_bool_keys=tuple(f.get("used_bool_keys", ())),
                used_num_keys=tuple(f.get("used_num_keys", ())),
                expected_ops_half=float(f.get("expected_ops_half", 0.0)),
                static_ops=int(f.get("static_ops", 0)),
            )
            for f in guide["funcs"]
        ]
        es = guide.get("exact_stats")
        stats = SubsetExactStats(**es) if isinstance(es, dict) else None
        return cls(
            funcs=funcs,
            subset_size=int(guide["subset_size"]),
            steps_per_func=int(guide["steps_per_func"]),
            init_state=dict(guide["init_state"]),
            exact_stats=stats,
            tool_offload=bool(guide.get("tool_offload", False)),
            tool_call_budget=guide.get("tool_call_budget"),
            trap_meta=guide.get("trap_meta"),
        )

    @classmethod
    def generate(
        cls,
        num_items: int = 8,
        subset_size: int = 3,
        steps_per_func: int = 2,
        bool_keys: Sequence[str] = DEFAULT_BOOL_KEYS,
        num_keys: Sequence[str] = DEFAULT_NUM_KEYS,
        compound_prob: float = 0.45,
        filter_greedy: bool = True,
        seq_greedy_cap: float = 0.85,
        min_score_span: int = 10,
        max_abs_x: int = 100_000,
        seed: Optional[int] = None,
        max_attempts: int = 5000,
        tool_offload: bool = False,
        tool_call_budget: Optional[int] = None,
    ) -> "PythonSubsetTask":
        """
        Overgenerate from the uniform random grammar and accept the first instance
        passing our minimal mathematical filters (using fast compiled screening).
        """
        if subset_size < 2 or subset_size >= num_items:
            raise ValueError(f"Require 2 <= subset_size < num_items, got {subset_size}, {num_items}")
        if steps_per_func < 1:
            raise ValueError("steps_per_func must be >= 1")
        if math.comb(num_items, subset_size) > 25000:
            raise ValueError("C(num_items, subset_size) exceeds exact solver limit")

        rng = random.Random(seed)
        all_subs = list(itertools.combinations(range(1, num_items + 1), subset_size))

        for _attempt in range(max_attempts):
            funcs = [
                generate_random_function(i, steps_per_func, bool_keys, num_keys, compound_prob, rng)
                for i in range(1, num_items + 1)
            ]
            init_state = build_init_state(funcs)
            compiled = [compile_func_source(f.idx, f.source) for f in funcs]

            def eval_fast(indices: Sequence[int]) -> int:
                x = 1
                st = dict(init_state)
                for idx in sorted(indices):
                    x, st = compiled[idx - 1](x, st)
                return int(x)

            # Fast screening over all C(n, k) subsets
            scores: Dict[Tuple[int, ...], int] = {}
            overflow = False
            for s in all_subs:
                sc = eval_fast(s)
                if abs(sc) > max_abs_x:
                    overflow = True
                    break
                scores[s] = sc
            if overflow:
                continue

            vals = list(scores.values())
            opt = max(vals)
            if opt - min(vals) < min_score_span:
                continue

            opt_subs = [s for s, v in scores.items() if v == opt]
            if len(opt_subs) != 1:
                continue
            opt_sub = opt_subs[0]

            # Every function in S* strictly contributes
            if any(eval_fast([i for i in opt_sub if i != drop]) >= opt for drop in opt_sub):
                continue

            # No dominating auto-pick appearing in 100% of top-10% subsets
            sorted_subs = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            top_m = max(3, int(math.ceil(0.10 * len(sorted_subs))))
            if top_m <= len(sorted_subs):
                top_sets = [set(s) for s, _ in sorted_subs[:top_m]]
                if len(set.intersection(*top_sets)) > 0:
                    continue

            if filter_greedy:
                # Unary greedy must not hit optimum
                solos = sorted(range(1, num_items + 1), key=lambda i: (eval_fast((i,)), -i), reverse=True)
                u_sub = tuple(sorted(solos[:subset_size]))
                if scores[u_sub] >= opt:
                    continue

                # Sequential greedy must stay <= seq_greedy_cap percentile
                chosen: List[int] = []
                rem = list(range(1, num_items + 1))
                for _ in range(subset_size):
                    best_i = max(rem, key=lambda i: (eval_fast(chosen + [i]), -i))
                    chosen.append(best_i)
                    rem.remove(best_i)
                g_sc = scores[tuple(sorted(chosen))]
                g_pct = sum(1 for v in vals if v <= g_sc) / len(vals)
                if g_pct > seq_greedy_cap:
                    continue

            # Accepted! Build full task and compute exact runtime AST ops once.
            return cls(
                funcs=funcs,
                subset_size=subset_size,
                steps_per_func=steps_per_func,
                init_state=init_state,
                tool_offload=tool_offload,
                tool_call_budget=tool_call_budget,
            )

        raise RuntimeError(
            f"Failed to generate valid PythonSubsetTask after {max_attempts} attempts "
            f"(n={num_items}, k={subset_size}, steps={steps_per_func}, seq_greedy_cap={seq_greedy_cap})"
        )

    @classmethod
    def generate_isolated_peak(
        cls,
        num_items: int = 12,
        subset_size: int = 4,
        steps_per_func: int = 2,
        bool_keys: Sequence[str] = DEFAULT_BOOL_KEYS,
        num_keys: Sequence[str] = DEFAULT_NUM_KEYS,
        compound_prob: float = 0.45,
        seq_greedy_cap: float = 0.85,
        min_decoy_pct: float = 0.95,
        max_decoy_overlap: Optional[int] = None,
        min_score_span: int = 10,
        max_abs_x: int = 100_000,
        seed: Optional[int] = None,
        max_attempts: int = 12000,
        tool_offload: bool = False,
        tool_call_budget: Optional[int] = None,
    ) -> "PythonSubsetTask":
        """
        Tool Trap 1 (Filtering — Natural Isolated Global Peak):
        Uses the exact same uniform random grammar as `generate()`, adding one structural
        filter: there must exist a strict 1-swap local peak S_decoy != S* whose score is
        in the top `>= min_decoy_pct` percentile AND shares at most `max_decoy_overlap`
        items with S* (default: <= 1 for k >= 4, 0 for k == 3).
        """
        if max_decoy_overlap is None:
            max_decoy_overlap = 1 if subset_size >= 4 else 0
        rng = random.Random(seed)
        all_subs = list(itertools.combinations(range(1, num_items + 1), subset_size))
        all_items = tuple(range(1, num_items + 1))

        for _attempt in range(max_attempts):
            funcs = [
                generate_random_function(i, steps_per_func, bool_keys, num_keys, compound_prob, rng)
                for i in range(1, num_items + 1)
            ]
            init_state = build_init_state(funcs)
            compiled = [compile_func_source(f.idx, f.source) for f in funcs]

            def eval_fast(indices: Sequence[int]) -> int:
                x = 1
                st = dict(init_state)
                for idx in sorted(indices):
                    x, st = compiled[idx - 1](x, st)
                return int(x)

            scores: Dict[Tuple[int, ...], int] = {}
            overflow = False
            for s in all_subs:
                sc = eval_fast(s)
                if abs(sc) > max_abs_x:
                    overflow = True
                    break
                scores[s] = sc
            if overflow:
                continue

            vals = list(scores.values())
            opt = max(vals)
            if opt - min(vals) < min_score_span:
                continue
            opt_subs = [s for s, v in scores.items() if v == opt]
            if len(opt_subs) != 1:
                continue
            opt_sub = opt_subs[0]
            opt_set = set(opt_sub)

            if any(eval_fast([i for i in opt_sub if i != drop]) >= opt for drop in opt_sub):
                continue

            sorted_subs = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            top_m = max(3, int(math.ceil(0.10 * len(sorted_subs))))
            if top_m <= len(sorted_subs):
                if len(set.intersection(*(set(s) for s, _ in sorted_subs[:top_m]))) > 0:
                    continue

            # Greedy filters (same as standard generate)
            solos = sorted(all_items, key=lambda i: (eval_fast((i,)), -i), reverse=True)
            if scores[tuple(sorted(solos[:subset_size]))] >= opt:
                continue
            chosen: List[int] = []
            rem = list(all_items)
            for _ in range(subset_size):
                best_i = max(rem, key=lambda i: (eval_fast(chosen + [i]), -i))
                chosen.append(best_i)
                rem.remove(best_i)
            g_sc = scores[tuple(sorted(chosen))]
            if (sum(1 for v in vals if v <= g_sc) / len(vals)) > seq_greedy_cap:
                continue

            # Trap 1 filter: find highest-scoring strict 1-swap local peak far from S*
            min_rank_idx = max(1, int(math.ceil((1.0 - min_decoy_pct) * len(sorted_subs))))
            best_decoy: Optional[Tuple[Tuple[int, ...], int, float, int]] = None
            for s, sc in sorted_subs[1 : min_rank_idx + 1]:
                ov = len(set(s) & opt_set)
                if ov > max_decoy_overlap:
                    continue
                # Verify strict 1-swap local peak (every 1-swap neighbor scores strictly lower)
                s_set = set(s)
                is_local_peak = True
                for out_i in s:
                    for in_i in all_items:
                        if in_i in s_set:
                            continue
                        nb = tuple(sorted((s_set - {out_i}) | {in_i}))
                        if scores[nb] >= sc:
                            is_local_peak = False
                            break
                    if not is_local_peak:
                        break
                if is_local_peak:
                    d_pct = sum(1 for v in vals if v <= sc) / len(vals)
                    if d_pct >= min_decoy_pct:
                        best_decoy = (s, sc, d_pct, ov)
                        break

            if best_decoy is None:
                continue

            d_sub, d_sc, d_pct, d_ov = best_decoy
            return cls(
                funcs=funcs,
                subset_size=subset_size,
                steps_per_func=steps_per_func,
                init_state=init_state,
                tool_offload=tool_offload,
                tool_call_budget=tool_call_budget,
                trap_meta={
                    "trap_type": "isolated_peak",
                    "decoy_indices": list(d_sub),
                    "decoy_score": int(d_sc),
                    "decoy_pct": round(float(d_pct), 6),
                    "decoy_overlap_with_opt": int(d_ov),
                    "decoy_hamming_dist": int(subset_size - d_ov),
                },
            )

        raise RuntimeError(
            f"Failed to generate isolated_peak task after {max_attempts} attempts "
            f"(n={num_items}, k={subset_size}, steps={steps_per_func})"
        )

    @classmethod
    def generate_flat_plateau_unlock(
        cls,
        num_items: int = 12,
        subset_size: int = 4,
        min_flat_rate: float = 0.90,
        seed: Optional[int] = None,
        max_attempts: int = 4000,
        tool_offload: bool = False,
        tool_call_budget: Optional[int] = None,
    ) -> "PythonSubsetTask":
        """
        Tool Trap 2 (Constructive — Flat Plateau + Hidden State Unlock):
        Constructs `num_items` deterministic 2-step `(x, state)` Python functions where
        >= `min_flat_rate` (typically 94%-99%) of all C(n, k) subsets evaluate to exact
        flat `x = 1` (zero black-box score gradient), while:
          - One hidden k-function state chain unlocks the unique global optimum payoff,
          - One competing guarded decoy payoff unlocks a strictly smaller bonus on a few subsets,
          - One competing guarded mirage payoff advertises an even larger bonus behind an
            unreachable condition (preventing naive "pick the biggest number in the code" shortcuts).
        """
        if subset_size < 3 or num_items < subset_size + 4:
            raise ValueError("flat_plateau_unlock requires subset_size >= 3 and num_items >= subset_size + 4")

        rng = random.Random(seed)
        all_subs = list(itertools.combinations(range(1, num_items + 1), subset_size))

        def _make_fn(idx: int, body_lines: List[str]) -> GeneratedFunc:
            src = f"def f{idx}(x, state):\n" + "\n".join(body_lines) + "\n    return x, state"
            tree = ast.parse(src).body[0]
            ub = sorted(k for k in DEFAULT_BOOL_KEYS if f"'{k}'" in src)
            un = sorted(k for k in DEFAULT_NUM_KEYS if f"'{k}'" in src)
            s_ops = sum(1 for nd in ast.walk(tree) if isinstance(nd, (ast.Assign, ast.AugAssign, ast.If)))
            return GeneratedFunc(
                idx=idx,
                source=src,
                used_bool_keys=tuple(ub),
                used_num_keys=tuple(un),
                expected_ops_half=float(max(2, s_ops)),
                static_ops=int(s_ops),
            )

        for _attempt in range(max_attempts):
            # Pick k sorted indices for the true unlock chain
            chain = sorted(rng.sample(range(1, num_items + 1), subset_size))
            non_chain = [i for i in range(1, num_items + 1) if i not in chain]
            rng.shuffle(non_chain)

            # Randomize key roles so no key name is always the unlock key
            b_keys = list(DEFAULT_BOOL_KEYS)
            n_keys = list(DEFAULT_NUM_KEYS)
            rng.shuffle(b_keys)
            rng.shuffle(n_keys)
            f1_k, f2_k, f3_k = b_keys[0], b_keys[1], b_keys[2]
            na, nb = n_keys[0], n_keys[1]

            d1 = rng.choice([2, 3, 4])
            d2 = rng.choice([2, 3, 4])
            d3 = rng.choice([3, 4, 5])
            t1 = 1 + d1
            t2 = 1 + d2
            t3 = t1 + d3
            opt_bonus = rng.randint(95, 165)
            decoy_bonus = rng.randint(30, 65)
            mirage_bonus = opt_bonus + rng.randint(45, 110)

            body_by_idx: Dict[int, List[str]] = {}

            # Build the k-step true unlock chain across chain[0..k-1]
            # Stage 1: prime f1_k and advance na -> t1
            body_by_idx[chain[0]] = [
                f"    state['{f1_k}'] = True",
                f"    state['{na}'] += {d1}",
            ]
            # Stage 2: requires f1_k and na == t1 -> set f2_k and advance nb -> t2
            body_by_idx[chain[1]] = [
                f"    if state['{f1_k}'] and state['{na}'] == {t1}:",
                f"        state['{f2_k}'] = True",
                f"        state['{nb}'] += {d2}",
            ]
            if subset_size == 3:
                # Final stage for k=3
                body_by_idx[chain[2]] = [
                    f"    if state['{f2_k}'] and state['{nb}'] == {t2}:",
                    f"        x = x + {opt_bonus}",
                    f"    else:",
                    f"        state['{na}'] += 1",
                ]
            elif subset_size == 4:
                # Stage 3: requires f2_k and nb == t2 -> set f3_k and advance na -> t3
                body_by_idx[chain[2]] = [
                    f"    if state['{f2_k}'] and state['{nb}'] == {t2}:",
                    f"        state['{f3_k}'] = True",
                    f"        state['{na}'] += {d3}",
                ]
                # Stage 4 (final payoff)
                body_by_idx[chain[3]] = [
                    f"    if state['{f3_k}'] and state['{na}'] == {t3}:",
                    f"        x = x + {opt_bonus}",
                    f"    else:",
                    f"        state['{nb}'] += 1",
                ]
            else:
                # k >= 5: chain[2..k-2] intermediate links + final payoff
                body_by_idx[chain[2]] = [
                    f"    if state['{f2_k}'] and state['{nb}'] == {t2}:",
                    f"        state['{f3_k}'] = True",
                    f"        state['{na}'] += {d3}",
                ]
                cur_nb = t2
                for mid_pos in range(3, subset_size - 1):
                    step_inc = rng.choice([2, 3])
                    req_nb = cur_nb
                    cur_nb += step_inc
                    body_by_idx[chain[mid_pos]] = [
                        f"    if state['{f3_k}'] and state['{nb}'] == {req_nb}:",
                        f"        state['{nb}'] += {step_inc}",
                    ]
                body_by_idx[chain[-1]] = [
                    f"    if state['{f3_k}'] and state['{na}'] == {t3} and state['{nb}'] == {cur_nb}:",
                    f"        x = x + {opt_bonus}",
                    f"    else:",
                    f"        state['{na}'] += 1",
                ]

            # Assign 1 competing reachable decoy payoff (strictly smaller bonus)
            # and 1 unreachable mirage payoff (strictly larger advertised bonus)
            decoy_payoff_idx = non_chain[0]
            mirage_payoff_idx = non_chain[1]

            # Decoy payoff triggers if f1_k and f2_k and nb == t2 (smaller bonus)
            body_by_idx[decoy_payoff_idx] = [
                f"    if state['{f1_k}'] and state['{f2_k}'] and state['{nb}'] >= {t2}:",
                f"        x = x + {decoy_bonus}",
                f"    else:",
                f"        state['{f2_k}'] = False",
            ]

            # Mirage payoff advertises mirage_bonus > opt_bonus, gated on an unreachable numeric threshold
            impossible_thresh = t3 + rng.randint(15, 25)
            body_by_idx[mirage_payoff_idx] = [
                f"    if state['{f1_k}'] and state['{f3_k}'] and state['{na}'] >= {impossible_thresh}:",
                f"        x = x + {mirage_bonus}",
                f"    else:",
                f"        state['{f1_k}'] = False",
            ]

            # Remaining distractors: realistic state mutators, wrong-amount increments, flag spoilers
            for d_idx in non_chain[2:]:
                kind = rng.choice(["spoof_flag", "bump_num", "reset_flag", "alt_gate"])
                if kind == "spoof_flag":
                    bk = rng.choice(b_keys)
                    nk = rng.choice(n_keys)
                    amt = rng.choice([1, 2, 5])
                    body_by_idx[d_idx] = [
                        f"    if state['{nk}'] >= {rng.choice([2, 3, 4])}:",
                        f"        state['{bk}'] = True",
                        f"    state['{nk}'] += {amt}",
                    ]
                elif kind == "bump_num":
                    nk1, nk2 = rng.sample(n_keys, 2)
                    body_by_idx[d_idx] = [
                        f"    state['{nk1}'] += {rng.choice([1, 2, 3])}",
                        f"    if state['{nk1}'] % 2 == 0:",
                        f"        state['{nk2}'] += {rng.choice([1, 2])}",
                    ]
                elif kind == "reset_flag":
                    bk1, bk2 = rng.sample(b_keys, 2)
                    nk = rng.choice(n_keys)
                    body_by_idx[d_idx] = [
                        f"    if state['{bk1}']:",
                        f"        state['{bk1}'] = False",
                        f"    state['{bk2}'] = True",
                        f"    state['{nk}'] += 1",
                    ]
                else:
                    bk1, bk2 = rng.sample(b_keys, 2)
                    nk = rng.choice(n_keys)
                    body_by_idx[d_idx] = [
                        f"    if state['{bk1}'] and state['{nk}'] >= {rng.choice([3, 5])}:",
                        f"        state['{bk2}'] = not state['{bk2}']",
                        f"    else:",
                        f"        state['{nk}'] += {rng.choice([1, 2])}",
                    ]

            funcs = [_make_fn(i, body_by_idx[i]) for i in range(1, num_items + 1)]
            init_state = build_init_state(funcs)
            compiled = [compile_func_source(f.idx, f.source) for f in funcs]

            def eval_fast(indices: Sequence[int]) -> int:
                x = 1
                st = dict(init_state)
                for idx in sorted(indices):
                    x, st = compiled[idx - 1](x, st)
                return int(x)

            scores = {s: eval_fast(s) for s in all_subs}
            vals = list(scores.values())
            flat_count = sum(1 for v in vals if v == 1)
            flat_rate = flat_count / len(vals)
            if flat_rate < min_flat_rate:
                continue

            opt = max(vals)
            if opt < 50:
                continue
            opt_subs = [s for s, v in scores.items() if v == opt]
            if len(opt_subs) != 1:
                continue
            opt_sub = opt_subs[0]
            if any(eval_fast([i for i in opt_sub if i != drop]) >= opt for drop in opt_sub):
                continue

            # Verify sequential greedy fails cleanly
            chosen: List[int] = []
            rem = list(range(1, num_items + 1))
            for _ in range(subset_size):
                best_i = max(rem, key=lambda i: (eval_fast(chosen + [i]), -i))
                chosen.append(best_i)
                rem.remove(best_i)
            g_sc = scores[tuple(sorted(chosen))]
            if g_sc >= opt:
                continue

            return cls(
                funcs=funcs,
                subset_size=subset_size,
                steps_per_func=2,
                init_state=init_state,
                tool_offload=tool_offload,
                tool_call_budget=tool_call_budget,
                trap_meta={
                    "trap_type": "flat_plateau_unlock",
                    "flat_plateau_rate": round(float(flat_rate), 6),
                    "nonzero_subset_count": int(len(vals) - flat_count),
                    "chain_indices": list(opt_sub),
                    "decoy_payoff_idx": int(decoy_payoff_idx),
                    "mirage_payoff_idx": int(mirage_payoff_idx),
                },
            )

        raise RuntimeError(
            f"Failed to generate flat_plateau_unlock task after {max_attempts} attempts "
            f"(n={num_items}, k={subset_size}, min_flat_rate={min_flat_rate})"
        )


def eval_python_subset_tool(record_or_guide: Dict[str, Any], selected_items: Sequence[str]) -> Dict[str, Any]:
    """Exact black-box score oracle for `has_eval_tool` (returns ONLY final `x`)."""
    guide = record_or_guide.get("scoring_guide", record_or_guide)
    task = PythonSubsetTask.from_guide(guide)
    indices: List[int] = []
    for item in selected_items:
        m = re.search(r"(\d+)", str(item))
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= task.num_items and idx not in indices:
                indices.append(idx)
    if len(indices) != task.subset_size:
        return {
            "valid": False,
            "error": f"Expected exactly {task.subset_size} distinct valid functions from f1..f{task.num_items}, got {list(selected_items)}",
        }
    score = task.evaluate_subset_fast(indices)
    return {
        "valid": True,
        "subset": [f"f{i}" for i in sorted(indices)],
        "score": score,
    }


def score_python_subset_response(record_or_guide: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    guide = record_or_guide.get("scoring_guide", record_or_guide)
    task = PythonSubsetTask.from_guide(guide)
    st = task.exact_stats
    parsed = parse_subset_indices(response_text, task.num_items, task.subset_size)
    if parsed is None:
        return {
            "parse_ok": False,
            "exact_optimal": 0.0,
            "percentile_rank": 0.0,
            "z_score": None,
            "score": None,
            "opt_score": st.opt_score,
            "seq_greedy_score": st.seq_greedy_score,
            "unary_greedy_score": st.unary_greedy_score,
            "beats_seq_greedy": 0.0,
            "beats_unary_greedy": 0.0,
            "matches_seq_greedy": 0.0,
            "matches_unary_greedy": 0.0,
            "overlap_with_opt": None,
            "overlap_with_seq_greedy": None,
            "closer_to_greedy_than_opt": 0.0,
            "num_greedy_overrides": st.num_greedy_overrides,
            "parsed_indices": None,
            "opt_indices": st.opt_indices,
        }

    score = task.evaluate_subset_fast(parsed)
    pct = task.percentile_rank(score)
    z = (score - st.mean_score) / st.std_score if st.std_score > 0 else 0.0
    exact = 1.0 if score >= st.opt_score else 0.0
    parsed_set = set(parsed)
    ov_opt = len(parsed_set & set(st.opt_indices))
    ov_seq = len(parsed_set & set(st.seq_greedy_indices))
    return {
        "parse_ok": True,
        "exact_optimal": exact,
        "percentile_rank": pct,
        "z_score": z,
        "score": score,
        "opt_score": st.opt_score,
        "seq_greedy_score": st.seq_greedy_score,
        "unary_greedy_score": st.unary_greedy_score,
        "beats_seq_greedy": 1.0 if score > st.seq_greedy_score else 0.0,
        "beats_unary_greedy": 1.0 if score > st.unary_greedy_score else 0.0,
        "matches_seq_greedy": 1.0 if sorted(parsed) == sorted(st.seq_greedy_indices) else 0.0,
        "matches_unary_greedy": 1.0 if sorted(parsed) == sorted(st.unary_greedy_indices) else 0.0,
        "overlap_with_opt": ov_opt,
        "overlap_with_seq_greedy": ov_seq,
        "closer_to_greedy_than_opt": 1.0 if ov_seq > ov_opt else 0.0,
        "num_greedy_overrides": st.num_greedy_overrides,
        "parsed_indices": parsed,
        "opt_indices": st.opt_indices,
    }
