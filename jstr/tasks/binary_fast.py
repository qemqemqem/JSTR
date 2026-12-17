"""
Vectorised exact enumeration for the binary 2^n Python subset task.

`eval_all_binary_dfs` in `python_binary.py` walks all 2^n subsets one Python function call
at a time, which is fine up to n = 14 but takes minutes at n = 24. This module runs the same
generated functions over numpy arrays that hold the state of every prefix subset at once,
so 2^24 subsets take seconds.

How it works: the generated functions use a tiny grammar (assignments to `x` or
`state["k"]`, single-level `if`/`else`, `+ - * %`, comparisons, `and`/`or`/`not`). We parse
each function's source with `ast` and interpret it over arrays, executing `if` bodies under
boolean masks. Layer i holds the 2^i prefix states; applying f_{i+1} to a copy and
concatenating doubles the layer, so index bit i means "f_{i+1} included", the same mask
convention as `eval_all_binary_dfs`.

`tests/test_binary_fast.py` checks scores match the DFS exactly on generated instances.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Sequence

import numpy as np

_INT = np.int64
_OVERFLOW_GUARD = 2**61


def _eval(node: ast.AST, env: Dict[str, np.ndarray]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id != "x":
            raise ValueError(f"unsupported name {node.id!r}")
        return env["x"]
    if isinstance(node, ast.Subscript):
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if not (isinstance(node.value, ast.Name) and node.value.id == "state" and isinstance(key, str)):
            raise ValueError(f"unsupported subscript {ast.dump(node)}")
        return env[key]
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Mod):
            return np.mod(left, right)  # same sign convention as Python ints
        raise ValueError(f"unsupported binop {type(node.op).__name__}")
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, env)
        if isinstance(node.op, ast.Not):
            return np.logical_not(val)
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"unsupported unary {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        vals = [np.asarray(_eval(v, env)).astype(bool) for v in node.values]
        fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        out = vals[0]
        for v in vals[1:]:
            out = fn(out, v)
        return out
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1:
            raise ValueError("chained comparisons unsupported")
        left, right = _eval(node.left, env), _eval(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.GtE):
            return left >= right
        if isinstance(op, ast.Gt):
            return left > right
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.Lt):
            return left < right
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        raise ValueError(f"unsupported compare {type(op).__name__}")
    raise ValueError(f"unsupported expression {ast.dump(node)}")


def _target_key(t: ast.AST) -> str:
    if isinstance(t, ast.Name) and t.id == "x":
        return "x"
    if (
        isinstance(t, ast.Subscript)
        and isinstance(t.value, ast.Name)
        and t.value.id == "state"
        and isinstance(t.slice, ast.Constant)
    ):
        return str(t.slice.value)
    raise ValueError(f"unsupported assignment target {ast.dump(t)}")


def _exec(stmts: Sequence[ast.stmt], env: Dict[str, np.ndarray], mask: Any) -> None:
    for st in stmts:
        if isinstance(st, ast.Return):
            return
        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise ValueError("multiple assignment targets unsupported")
            key = _target_key(st.targets[0])
            val = _eval(st.value, env)
            old = env[key]
            new = np.broadcast_to(np.asarray(val, dtype=old.dtype), old.shape)
            env[key] = new.copy() if mask is None else np.where(mask, new, old)
            continue
        if isinstance(st, ast.If):
            cond = np.broadcast_to(np.asarray(_eval(st.test, env)).astype(bool), env["x"].shape)
            then_mask = cond if mask is None else (mask & cond)
            else_mask = ~cond if mask is None else (mask & ~cond)
            _exec(st.body, env, then_mask)
            if st.orelse:
                _exec(st.orelse, env, else_mask)
            continue
        raise ValueError(f"unsupported statement {ast.dump(st)}")


def _func_body(source: str) -> List[ast.stmt]:
    fdef = ast.parse(source).body[0]
    if not isinstance(fdef, ast.FunctionDef):
        raise ValueError("expected a function definition")
    return fdef.body


def eval_all_binary_numpy(sources: Sequence[str], init_state: Dict[str, Any], cost_per_fn: int = 1) -> np.ndarray:
    """Scores of all 2^n subsets (index bit i = f_{i+1} included), as an int64 array."""
    bodies = [_func_body(s) for s in sources]
    env: Dict[str, np.ndarray] = {"x": np.array([1], dtype=_INT)}
    for k, v in init_state.items():
        env[k] = np.array([v], dtype=bool if isinstance(v, bool) else _INT)
    count = np.zeros(1, dtype=np.int16)
    for body in bodies:
        new_env = {k: v.copy() for k, v in env.items()}
        _exec(body, new_env, None)
        for k in env:
            env[k] = np.concatenate([env[k], new_env[k]])
        count = np.concatenate([count, count + 1])
        if np.abs(env["x"]).max() > _OVERFLOW_GUARD:
            raise OverflowError("x left the safe int64 range")
    return env["x"] - cost_per_fn * count.astype(_INT)


def eval_subset_python(sources: Sequence[str], init_state: Dict[str, Any], indices: Sequence[int]) -> int:
    """Score one subset with plain Python execution (used for scoring at large n)."""
    from jstr.tasks.python_subset import compile_func_source

    x, st = 1, dict(init_state)
    clean = sorted(set(indices))
    for idx in clean:
        x, st = compile_func_source(idx, sources[idx - 1])(x, dict(st))
    return int(x) - len(clean)
