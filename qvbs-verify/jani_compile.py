#!/usr/bin/env python3
"""Universal JANI-to-Binary-IR (.qir) compiler for QVBS / QComp CTMC, DTMC, and MDP benchmarks."""

from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import gzip
import itertools
import json
import math
import os
import struct
import sys
from typing import Any

sys.set_int_max_str_digits(50000)

QIR_MAGIC = b"QIR2"

# Bytecode opcodes (matches qvbs_common.hpp)
OP_CONST = 0      # arg: uint32 const_idx
OP_VAR = 1        # arg: uint32 var_idx
OP_ADD = 2
OP_SUB = 3
OP_MUL = 4
OP_DIV = 5
OP_MOD = 6
OP_POW = 7
OP_MIN = 8
OP_MAX = 9
OP_FLOOR = 10
OP_CEIL = 11
OP_ABS = 12
OP_NEG = 13
OP_EQ = 14
OP_NEQ = 15
OP_LT = 16
OP_LE = 17
OP_GT = 18
OP_GE = 19
OP_AND = 20
OP_OR = 21
OP_NOT = 22
OP_ITE = 23
OP_IMP = 24
OP_LOG = 25

MODEL_DTMC = 0
MODEL_CTMC = 1
MODEL_MDP = 2

PROP_PROB_UNBOUNDED = 0
PROP_PROB_TIME_BOUNDED = 1
PROP_PROB_STEP_BOUNDED = 2
PROP_EXP_TIME_INSTANT = 3
PROP_EXP_CUM_TIME = 4
PROP_EXP_STEP_INSTANT = 5
PROP_EXP_REACH = 6
PROP_STEADY = 7
PROP_KILLED_PREFIX = 8

FILTER_VALUES = 0
FILTER_MIN = 1
FILTER_MAX = 2
FILTER_AVG = 3

ACC_NONE = 0
ACC_TIME = 1
ACC_STEPS = 2
ACC_EXIT = 3


def load_json_smart(path: str) -> Any:
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"), parse_float=Decimal)


def fraction_to_interval(frac: Fraction) -> tuple[float, float]:
    """Convert an exact Fraction to a guaranteed enclosing IEEE-754 double interval [lo, hi]."""
    if frac == 0:
        return (0.0, 0.0)
    # Use integer division if exact integer
    if frac.denominator == 1:
        n = frac.numerator
        f = float(n)
        fn = Fraction(f)
        if fn == frac:
            return (f, f)
        if fn < frac:
            return (f, math.nextafter(f, math.inf))
        return (math.nextafter(f, -math.inf), f)
    # Approximate cleanly by shifting binary exponent so quotient stays within exact double precision
    neg = frac < 0
    a = -frac if neg else frac
    num, den = a.numerator, a.denominator
    shift = max(0, den.bit_length() - num.bit_length() + 60)
    # Floor of (a * 2^shift) -> exact integer -> ldexp back, giving faithful approximation
    f = float(a)
    if math.isinf(f):
        return (-math.inf, -sys.float_info.max) if neg else (sys.float_info.max, math.inf)
    if f == 0.0:
        return (-math.nextafter(0.0, math.inf), 0.0) if neg else (0.0, math.nextafter(0.0, math.inf))
    exact_f = Fraction(f)
    if exact_f == a:
        lo_pos, hi_pos = f, f
    elif exact_f < a:
        lo_pos = f
        hi_pos = f
        while Fraction(hi_pos) < a:
            hi_pos = math.nextafter(hi_pos, math.inf)
    else:
        hi_pos = f
        lo_pos = f
        while Fraction(lo_pos) > a:
            lo_pos = math.nextafter(lo_pos, -math.inf)
    if neg:
        return (-hi_pos, -lo_pos)
    return (lo_pos, hi_pos)


def parse_const_value(val_str: str) -> Any:
    s = val_str.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if "/" in s and not s.startswith("{"):
        p, q = s.split("/", 1)
        return Fraction(int(p.strip()), int(q.strip()))
    try:
        return int(s)
    except ValueError:
        pass
    return Fraction(Decimal(s))


def try_eval_static(ast: Any, const_env: dict[str, Any]) -> Any:
    """Evaluate an AST purely over constants, returning Python int/Fraction/bool or None if dynamic."""
    if isinstance(ast, bool):
        return ast
    if isinstance(ast, int):
        return ast
    if isinstance(ast, Decimal):
        return Fraction(ast)
    if isinstance(ast, Fraction):
        return ast
    if isinstance(ast, float):
        return Fraction(Decimal(str(ast)))
    if isinstance(ast, str):
        if ast in const_env:
            return const_env[ast]
        return None
    if not isinstance(ast, dict):
        return None

    op = ast.get("op")
    if op == "ite":
        c = try_eval_static(ast["if"], const_env)
        if isinstance(c, bool):
            return try_eval_static(ast["then"] if c else ast["else"], const_env)
        return None

    if "exp" in ast and "left" not in ast:
        a = try_eval_static(ast["exp"], const_env)
        if a is None:
            return None
        if op == "¬":
            return not bool(a)
        if op == "floor":
            return math.floor(a)
        if op == "ceil":
            return math.ceil(a)
        if op == "abs":
            return abs(a)
        if op == "-":
            return -a
        return None

    if "left" in ast and "right" in ast:
        l = try_eval_static(ast["left"], const_env)
        r = try_eval_static(ast["right"], const_env)
        if op == "∧":
            if l is False or r is False:
                return False
            if l is True and r is True:
                return True
            if l is not None and r is not None:
                return bool(l) and bool(r)
            return None
        if op == "∨":
            if l is True or r is True:
                return True
            if l is False and r is False:
                return False
            if l is not None and r is not None:
                return bool(l) or bool(r)
            return None
        if op == "⇒":
            if l is False or r is True:
                return True
            if l is True and r is False:
                return False
            if l is not None and r is not None:
                return (not bool(l)) or bool(r)
            return None
        if l is None or r is None:
            return None
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return l * r
        if op == "/":
            if r == 0:
                return None
            return Fraction(l) / Fraction(r)
        if op == "%":
            return int(l) % int(r)
        if op == "pow":
            if isinstance(r, int) or (isinstance(r, Fraction) and r.denominator == 1):
                exp_i = int(r)
                if 0 <= exp_i <= 64 or l in (0, 1, -1):
                    return Fraction(l) ** exp_i if isinstance(l, Fraction) else (l ** exp_i if exp_i >= 0 else Fraction(l) ** exp_i)
            return Fraction(Decimal(str(float(l) ** float(r))))
        if op == "min":
            return min(l, r)
        if op == "max":
            return max(l, r)
        if op == "=":
            return l == r
        if op == "≠":
            return l != r
        if op == "<":
            return l < r
        if op == "≤":
            return l <= r
        if op == ">":
            return l > r
        if op == "≥":
            return l >= r
    return None


def inline_functions(ast: Any, funcs: dict[str, tuple[list[str], Any]], const_env: dict[str, Any]) -> Any:
    """Recursively inline JANI function calls (`op == 'call'`) and substitute known constants."""
    def subst(node: Any, params: dict[str, Any]) -> Any:
        if isinstance(node, (bool, int, Decimal, Fraction)):
            return node
        if isinstance(node, str):
            if node in params:
                return params[node]
            if node in const_env:
                return const_env[node]
            return node
        if isinstance(node, list):
            return [subst(x, params) for x in node]
        if isinstance(node, dict):
            if node.get("op") == "call":
                fn_name = node["function"]
                pnames, body = funcs[fn_name]
                args = [subst(a, params) for a in node.get("args", [])]
                local_params = dict(zip(pnames, args))
                return subst(body, local_params)
            return {k: (v if k in ("ref", "action", "location", "function", "name", "comment", "op") else subst(v, params))
                    for k, v in node.items()}
        return node

    return subst(ast, {})


def fold_ast(ast: Any, const_env: dict[str, Any]) -> Any:
    """Constant-fold subtrees that have no dynamic variables."""
    res = try_eval_static(ast, const_env)
    if res is not None:
        return res
    if not isinstance(ast, dict):
        return ast
    out = dict(ast)
    if "left" in out:
        out["left"] = fold_ast(out["left"], const_env)
    if "right" in out:
        out["right"] = fold_ast(out["right"], const_env)
    if "exp" in out:
        out["exp"] = fold_ast(out["exp"], const_env)
    if "if" in out:
        out["if"] = fold_ast(out["if"], const_env)
        out["then"] = fold_ast(out["then"], const_env)
        out["else"] = fold_ast(out["else"], const_env)

    # Clear positive/negative constant denominators in linear rational comparisons,
    # e.g., `(z / N) < 0.1` -> `z < 2`, eliminating IEEE binary64 boundary interval overlaps.
    op_cur = out.get("op")
    if op_cur in ("<", "≤", ">", "≥", "=", "≠") and "left" in out and "right" in out:
        def _is_num_const(x: Any) -> bool:
            return isinstance(x, (int, Decimal, Fraction)) and not isinstance(x, bool)
        flip_map = {"<": ">", "≤": "≥", ">": "<", "≥": "≤", "=": "=", "≠": "≠"}
        lhs, rhs, cur_op = out["left"], out["right"], op_cur
        swapped = False
        if not (isinstance(lhs, dict) and lhs.get("op") == "/"):
            if isinstance(rhs, dict) and rhs.get("op") == "/" and _is_num_const(lhs):
                lhs, rhs, cur_op, swapped = rhs, lhs, flip_map[cur_op], True
        if isinstance(lhs, dict) and lhs.get("op") == "/" and _is_num_const(rhs) and _is_num_const(lhs.get("right")):
            den_f = Fraction(lhs["right"])
            if den_f != 0:
                rhs_f = Fraction(rhs) * den_f
                new_rhs: Any = int(rhs_f) if rhs_f.denominator == 1 else rhs_f
                new_op = flip_map[cur_op] if den_f < 0 else cur_op
                out = {"op": new_op, "left": lhs["left"], "right": new_rhs}

    # Re-try after child folding (e.g. partial boolean fold)
    res2 = try_eval_static(out, const_env)
    return res2 if res2 is not None else out


def resolve_transient_vars(ast: Any, tr_exprs: dict[str, Any]) -> Any:
    """Substitute transient variable identifiers with their location-conditional expressions."""
    if isinstance(ast, str):
        if ast in tr_exprs:
            return resolve_transient_vars(tr_exprs[ast], tr_exprs)
        return ast
    if isinstance(ast, dict):
        out = {}
        for k, v in ast.items():
            if k in ("ref", "action", "location", "function", "name", "comment", "op"):
                out[k] = v
            else:
                out[k] = resolve_transient_vars(v, tr_exprs)
        return out
    if isinstance(ast, list):
        return [resolve_transient_vars(x, tr_exprs) for x in ast]
    return ast


class BytecodePool:
    def __init__(self, global_var_idx: dict[str, int], local_var_idx: dict[int, dict[str, int]]):
        self.global_var_idx = global_var_idx
        self.local_var_idx = local_var_idx
        self.const_intervals: list[tuple[float, float]] = []
        self.const_map: dict[tuple[float, float], int] = {}
        self.words: list[int] = []
        self.cur_scope = -1

    def add_const(self, val: Any) -> int:
        if isinstance(val, bool):
            pair = (1.0, 1.0) if val else (0.0, 0.0)
        elif isinstance(val, int):
            pair = fraction_to_interval(Fraction(val))
        elif isinstance(val, Decimal):
            pair = fraction_to_interval(Fraction(val))
        elif isinstance(val, Fraction):
            pair = fraction_to_interval(val)
        elif isinstance(val, float):
            pair = (val, val)
        else:
            raise ValueError(f"Unsupported constant literal: {val!r}")
        if pair in self.const_map:
            return self.const_map[pair]
        idx = len(self.const_intervals)
        self.const_intervals.append(pair)
        self.const_map[pair] = idx
        return idx

    def compile_expr(self, ast: Any, scope: int = -1) -> tuple[int, int]:
        self.cur_scope = scope
        start = len(self.words)
        self._emit(ast)
        return start, len(self.words) - start

    def _emit(self, ast: Any) -> None:
        if isinstance(ast, (bool, int, Decimal, Fraction, float)):
            idx = self.add_const(ast)
            self.words.extend([OP_CONST, idx])
            return
        if isinstance(ast, str):
            loc_map = self.local_var_idx.get(self.cur_scope, {})
            if ast in loc_map:
                self.words.extend([OP_VAR, loc_map[ast]])
                return
            if ast not in self.global_var_idx:
                raise KeyError(f"Unbound identifier in AST (scope={self.cur_scope}): {ast!r}")
            self.words.extend([OP_VAR, self.global_var_idx[ast]])
            return
        if not isinstance(ast, dict):
            raise ValueError(f"Unexpected AST node: {ast!r}")

        op = ast.get("op")
        if op == "ite":
            self._emit(ast["if"])
            self._emit(ast["then"])
            self._emit(ast["else"])
            self.words.append(OP_ITE)
            return

        if "exp" in ast and "left" not in ast:
            self._emit(ast["exp"])
            unary_map = {
                "¬": OP_NOT,
                "floor": OP_FLOOR,
                "ceil": OP_CEIL,
                "abs": OP_ABS,
                "-": OP_NEG,
            }
            if op not in unary_map:
                raise ValueError(f"Unsupported unary JANI op: {op!r}")
            self.words.append(unary_map[op])
            return

        if "left" in ast and "right" in ast:
            self._emit(ast["left"])
            self._emit(ast["right"])
            bin_map = {
                "+": OP_ADD,
                "-": OP_SUB,
                "*": OP_MUL,
                "/": OP_DIV,
                "%": OP_MOD,
                "pow": OP_POW,
                "min": OP_MIN,
                "max": OP_MAX,
                "=": OP_EQ,
                "≠": OP_NEQ,
                "<": OP_LT,
                "≤": OP_LE,
                ">": OP_GT,
                "≥": OP_GE,
                "∧": OP_AND,
                "∨": OP_OR,
                "⇒": OP_IMP,
            }
            if op not in bin_map:
                raise ValueError(f"Unsupported binary JANI op: {op!r}")
            self.words.append(bin_map[op])
            return

        raise ValueError(f"Cannot compile AST node: {ast!r}")


def parse_const_pins_from_restrict_initial(ri: Any, known_consts: dict[str, Any]) -> dict[str, int]:
    """Extract `var = c` conjunctive constraints from restrict-initial for fast initial-state filtering."""
    pins: dict[str, int] = {}
    if not isinstance(ri, dict):
        return pins
    op = ri.get("op")
    if op == "∧":
        pins.update(parse_const_pins_from_restrict_initial(ri["left"], known_consts))
        pins.update(parse_const_pins_from_restrict_initial(ri["right"], known_consts))
    elif op == "=":
        l, r = ri["left"], ri["right"]
        if isinstance(l, str) and l not in known_consts:
            v = try_eval_static(r, known_consts)
            if v is not None and v == int(v):
                pins[l] = int(v)
        elif isinstance(r, str) and r not in known_consts:
            v = try_eval_static(l, known_consts)
            if v is not None and v == int(v):
                pins[r] = int(v)
    return pins


def lower_budget_product(model, prop_name, const_env):
    """Saturate an integral destination reward counter, preserving zero-cost transitions."""
    p = next(p for p in model["properties"] if p["name"] == prop_name)["expression"]
    path = p.get("values", p).get("exp")
    if not isinstance(path, dict) or "reward-bounds" not in path:
        return
    reward, = path.pop("reward-bounds")
    bounds = reward["bounds"]
    side, = [k for k in ("upper", "lower") if k in bounds]
    if (model["type"] not in ("dtmc", "mdp") or path.get("op") != "U"
            or set(path) != {"op", "left", "right"} or reward["accumulate"] != ["steps"]
            or set(bounds) - {side, side + "-exclusive"} or bounds.get(side + "-exclusive")):
        raise ValueError("unsupported reward bound")
    limit = try_eval_static(bounds[side], const_env)
    if limit is None or limit != int(limit) or not 0 <= limit < 2**30:
        raise ValueError("budget must be a bounded nonnegative integer")
    limit = int(limit)
    cap = limit + int(side == "upper")
    counter = "__qvbs_budget"
    name = reward["exp"]
    var, = [v for v in model["variables"] if v["name"] == name]
    variables = model["variables"] + [v for a in model["automata"] for v in a.get("variables", [])]
    if (not var.get("transient") or var.get("initial-value") != 0
            or any(v["name"] == counter for v in variables)
            or any(tv["ref"] == name for a in model["automata"] for loc in a["locations"]
                   for tv in loc.get("transient-values", []))):
        raise ValueError("expected a zero-default destination reward")

    def valid_cost(expr):
        if isinstance(expr, dict) and expr.get("op") == "ite":
            return valid_cost(expr["then"]) and valid_cost(expr["else"])
        return isinstance(expr, (int, Decimal, Fraction)) and expr == int(expr) and 0 <= expr < 2**30

    writers = set()
    for a in model["automata"]:
        for edge in a["edges"]:
            for dest in edge["destinations"]:
                writes = [x for x in dest.get("assignments", []) if x["ref"] == name]
                if writes:
                    w, = writes
                    if w.get("index", 0) != 0 or not valid_cost(w["value"]):
                        raise ValueError("unsupported destination cost")
                    writers.add(a["name"])
                    dest["assignments"].append({"ref": counter, "value": {"op": "min", "left": cap,
                        "right": {"op": "+", "left": counter, "right": w["value"]}}})
    if len(writers) > 1:
        raise ValueError("multiple automata write the budget reward")
    model["variables"].append({"name": counter, "type": {"kind": "bounded", "base": "int",
        "lower-bound": 0, "upper-bound": cap}, "initial-value": 0})
    eligible = {"op": "≤" if side == "upper" else "≥", "left": counter, "right": limit}
    path["right"] = {"op": "∧", "left": path["right"], "right": eligible}
    if side == "upper":
        path["left"] = {"op": "∧", "left": path["left"], "right": eligible}


def compile_jani_to_qir(
    jani_path: str,
    out_qir_path: str,
    prop_name: str,
    const_overrides: dict[str, Any],
    var_bound: int | None = None,
) -> dict[str, Any]:
    j = load_json_smart(jani_path)
    jtype_str = j.get("type", "")
    model_type = {"dtmc": MODEL_DTMC, "ctmc": MODEL_CTMC, "mdp": MODEL_MDP}.get(jtype_str)
    if model_type is None:
        raise ValueError(f"Unsupported JANI model type: {jtype_str!r}")

    # 1. Resolve constants in order (allowing dependent constants and overrides)
    const_env: dict[str, Any] = dict(const_overrides)
    for c in j.get("constants", []):
        cname = c["name"]
        if cname in const_overrides:
            const_env[cname] = const_overrides[cname]
        elif "value" in c:
            val = try_eval_static(c["value"], const_env)
            if val is None:
                raise ValueError(f"Failed to resolve constant {cname}: {c['value']}")
            const_env[cname] = val
    # Handle boolean constants if typed bool
    for c in j.get("constants", []):
        cname = c["name"]
        if cname in const_env and c.get("type") == "bool" and not isinstance(const_env[cname], bool):
            const_env[cname] = bool(const_env[cname])

    lower_budget_product(j, prop_name, const_env)

    # 2. Extract global functions for AST inlining
    funcs: dict[str, tuple[list[str], Any]] = {}
    for fn in j.get("functions", []):
        pnames = [p["name"] for p in fn.get("parameters", [])]
        funcs[fn["name"]] = (pnames, fn["body"])

    # Also support automaton-local functions if present
    for a in j.get("automata", []):
        for fn in a.get("functions", []):
            pnames = [p["name"] for p in fn.get("parameters", [])]
            funcs[fn["name"]] = (pnames, fn["body"])

    def prep_raw(expr: Any) -> Any:
        return fold_ast(inline_functions(expr, funcs, const_env), const_env)

    # 3. Collect variables & locations
    # JANI global variables + automaton local variables (all non-transient become state vars)
    automata = j.get("automata", [])
    aut_loc_idx: dict[str, dict[str, int]] = {}
    aut_loc_var: dict[int, str] = {}
    var_specs: list[dict[str, Any]] = []
    transient_defaults: dict[str, Any] = {}
    transient_aut_writes: dict[str, dict[tuple[int, int], Any]] = {}

    def register_var(v: dict[str, Any], scope_aut: int = -1) -> None:
        vname = v["name"]
        if v.get("transient"):
            transient_defaults[vname] = prep_raw(v.get("initial-value", 0))
            return
        t = v.get("type")
        is_bounded = False
        lo, hi = 0, 0
        if t == "bool":
            is_bounded = True
            lo, hi = 0, 1
        elif isinstance(t, dict) and t.get("kind") == "bounded":
            is_bounded = True
            lo_raw = prep_raw(t["lower-bound"])
            hi_raw = prep_raw(t["upper-bound"])
            lo = int(lo_raw)
            hi = int(hi_raw)
        elif t == "int":
            if var_bound is not None:
                is_bounded = True
                lo, hi = 0, var_bound
        else:
            raise ValueError(f"Unsupported non-transient variable type {t!r} for {vname}")

        init_vals: list[int] | None = None
        if "initial-value" in v:
            iv = prep_raw(v["initial-value"])
            init_vals = [1 if iv is True else (0 if iv is False else int(iv))]
        var_specs.append({
            "name": vname,
            "is_bounded": is_bounded,
            "lo": lo,
            "hi": hi,
            "init_vals": init_vals,
            "scope": scope_aut,
        })

    for v in j.get("variables", []):
        register_var(v, -1)
    for ai, a in enumerate(automata):
        for v in a.get("variables", []):
            register_var(v, ai)

    # Location variables for automata with >1 location, plus location transient map
    for ai, a in enumerate(automata):
        locs = a["locations"]
        loc_map = {loc["name"]: li for li, loc in enumerate(locs)}
        aut_loc_idx[a["name"]] = loc_map
        init_locs = [loc_map[lname] for lname in a.get("initial-locations", [locs[0]["name"]])]
        if len(locs) > 1:
            lname = f"__loc_{ai}_{a['name']}"
            aut_loc_var[ai] = lname
            var_specs.append({
                "name": lname,
                "is_bounded": True,
                "lo": 0,
                "hi": len(locs) - 1,
                "init_vals": init_locs,
                "scope": -1,
            })
        for li, loc in enumerate(locs):
            for tv in loc.get("transient-values", []):
                tr_name = tv["ref"]
                transient_aut_writes.setdefault(tr_name, {})[(ai, li)] = prep_raw(tv["value"])

    global_var_idx: dict[str, int] = {}
    local_var_idx: dict[int, dict[str, int]] = {}
    var_idx: dict[str, int] = {}
    for i, vs in enumerate(var_specs):
        var_idx[vs["name"]] = i
        if vs["scope"] < 0:
            global_var_idx[vs["name"]] = i
        else:
            local_var_idx.setdefault(vs["scope"], {})[vs["name"]] = i

    # Build static expression for every transient variable from its location writers
    tr_exprs: dict[str, Any] = {}
    for tr_name, default_val in transient_defaults.items():
        writes = transient_aut_writes.get(tr_name, {})
        if not writes:
            tr_exprs[tr_name] = default_val
        else:
            auts = {ai for ai, _ in writes}
            assert len(auts) == 1, f"Multiple automata writing transient var {tr_name}"
            ai = next(iter(auts))
            if ai not in aut_loc_var:
                # 1-location automaton
                tr_exprs[tr_name] = next(iter(writes.values()))
            else:
                lvar = aut_loc_var[ai]
                expr = default_val
                for (_, li), rhs in sorted(writes.items(), reverse=True):
                    expr = {"op": "ite", "if": {"op": "=", "left": lvar, "right": li}, "then": rhs, "else": expr}
                tr_exprs[tr_name] = expr

    def prep_full(expr: Any) -> Any:
        e1 = inline_functions(expr, funcs, const_env)
        e2 = resolve_transient_vars(e1, tr_exprs)
        return fold_ast(e2, const_env)

    # 4. Enumerate initial states (usually 1; >1 for models like herman/bluetooth)
    ri_ast = j.get("restrict-initial", {}).get("exp", True)
    ri_full = prep_full(ri_ast)
    pins = parse_const_pins_from_restrict_initial(ri_full, const_env)
    domain_lists: list[list[int]] = []
    for vs in var_specs:
        if vs["init_vals"] is not None:
            domain_lists.append(vs["init_vals"])
        elif vs["name"] in pins:
            domain_lists.append([pins[vs["name"]]])
        else:
            assert vs["is_bounded"], f"Unbounded variable {vs['name']} lacks initial value"
            domain_lists.append(list(range(vs["lo"], vs["hi"] + 1)))

    # Filter Cartesian product using restrict-initial if >1 candidate
    total_cand = 1
    for dl in domain_lists:
        total_cand *= len(dl)
    if total_cand > 2_500_000:
        raise RuntimeError(f"Initial-state Cartesian product too large: {total_cand}")

    def eval_init_pred(node: Any, env: dict[str, int]) -> Any:
        if isinstance(node, (bool, int, Decimal, Fraction)):
            return node
        if isinstance(node, str):
            return env[node]
        op = node["op"]
        if op == "ite":
            return eval_init_pred(node["then"] if eval_init_pred(node["if"], env) else node["else"], env)
        if "exp" in node and "left" not in node:
            v = eval_init_pred(node["exp"], env)
            return (not v) if op == "¬" else (-v if op == "-" else math.floor(v))
        l = eval_init_pred(node["left"], env)
        r = eval_init_pred(node["right"], env)
        if op == "∧": return bool(l) and bool(r)
        if op == "∨": return bool(l) or bool(r)
        if op == "⇒": return (not bool(l)) or bool(r)
        if op == "=": return l == r
        if op == "≠": return l != r
        if op == "<": return l < r
        if op == "≤": return l <= r
        if op == ">": return l > r
        if op == "≥": return l >= r
        if op == "+": return l + r
        if op == "-": return l - r
        if op == "*": return l * r
        raise ValueError(f"Unsupported op in restrict-initial: {op}")

    init_states: list[tuple[int, ...]] = []
    var_names = [vs["name"] for vs in var_specs]
    for tup in itertools.product(*domain_lists):
        if ri_full is True:
            init_states.append(tup)
        else:
            env = dict(zip(var_names, tup))
            if bool(eval_init_pred(ri_full, env)):
                init_states.append(tup)
    if not init_states:
        raise RuntimeError("No valid initial states found")

    # 5. Parse target property
    target_prop = None
    for p in j.get("properties", []):
        if p["name"] == prop_name:
            target_prop = p
            break
    if target_prop is None:
        raise KeyError(f"Property {prop_name!r} not found in {jani_path}")

    pexpr = target_prop["expression"]
    filter_op = FILTER_VALUES
    vals_node = pexpr
    if isinstance(pexpr, dict) and pexpr.get("op") == "filter":
        fun_str = pexpr.get("fun", "values")
        filter_op = {"values": FILTER_VALUES, "min": FILTER_MIN, "max": FILTER_MAX, "avg": FILTER_AVG}[fun_str]
        vals_node = pexpr["values"]
    # Unwrap comparison wrapper e.g. `Pmin(...) > 5e-8` (for hill-toggle)
    threshold_cmp = None
    if isinstance(vals_node, dict) and vals_node.get("op") in (">", "≥", "<", "≤"):
        threshold_cmp = (vals_node["op"], prep_raw(vals_node["right"]))
        vals_node = vals_node["left"]

    vop = vals_node["op"]
    is_max = 1 if vop in ("Pmax", "Emax", "Smax") else 0
    pool = BytecodePool(global_var_idx, local_var_idx)

    safe_ast: Any = True
    goal_ast: Any = False
    state_rew_ast: Any = 0
    acc_mode = ACC_NONE
    time_lo = 0.0
    time_hi = 0.0
    step_bound = 0
    has_time_lower = 0
    reward_tr_var: str | None = None

    if vop in ("Pmin", "Pmax"):
        exp_node = vals_node["exp"]
        eop = exp_node.get("op")
        if eop == "F":
            safe_ast = True
            goal_ast = exp_node["exp"]
        elif eop == "U":
            safe_ast = exp_node["left"]
            goal_ast = exp_node["right"]
        else:
            raise ValueError(f"Unsupported path operator {eop!r} in {prop_name}")

    # 5. Extract `safe`, `goal`, `state_rew`
        if "time-bounds" in exp_node:
            tb = exp_node["time-bounds"]
            if "lower" in tb:
                lo_v = try_eval_static(prep_raw(tb["lower"]), const_env)
                time_lo = float(lo_v)
                has_time_lower = 1 if time_lo > 0.0 else 0
            if "upper" not in tb:
                if (model_type != MODEL_CTMC or "lower" not in tb or tb.get("lower-exclusive")
                        or lo_v < 0 or (lo_v > 0 and time_lo == 0) or var_bound is not None):
                    raise ValueError("unsupported infinite time window")
                prop_kind = PROP_KILLED_PREFIX
            else:
                u_v = try_eval_static(prep_raw(tb["upper"]), const_env)
                time_hi = float(u_v)
                prop_kind = PROP_PROB_TIME_BOUNDED
        elif "reward-bounds" in exp_node:
            raise ValueError(f"Reward-bounded until not supported yet: {prop_name}")
        elif "step-bounds" in exp_node:
            sb = exp_node["step-bounds"]
            u_v = try_eval_static(prep_raw(sb["upper"]), const_env)
            step_bound = int(u_v)
            prop_kind = PROP_PROB_STEP_BOUNDED
        else:
            prop_kind = PROP_PROB_UNBOUNDED
    elif vop in ("Smin", "Smax"):
        if set(vals_node) != {"op", "exp"} or var_bound is not None:
            raise ValueError("steady-state certificate requires a full finite model")
        # A general expression of destination-transient values needs its own
        # jump-reward semantics. Here impulses are supported for a named reward.
        dest_names = {asg["ref"] for a in automata for e in a.get("edges", [])
                      for d in e["destinations"] for asg in d.get("assignments", [])
                      if asg["ref"] in transient_defaults}
        def reads_impulse(expr, seen):
            if isinstance(expr, str):
                if expr in dest_names:
                    return True
                return expr in tr_exprs and expr not in seen and reads_impulse(tr_exprs[expr], seen | {expr})
            if isinstance(expr, dict):
                return any(reads_impulse(v, seen) for k,v in expr.items()
                           if k in {"if","then","else","exp","left","right"})
            return False
        raw_reward = vals_node["exp"]
        if reads_impulse(prep_raw(raw_reward), set()) and not (
                isinstance(raw_reward, str) and raw_reward in dest_names
                and transient_defaults[raw_reward] == 0
                and not reads_impulse(tr_exprs[raw_reward], set())):
            raise ValueError("unsupported composite or nonzero-default impulse")
        prop_kind = PROP_STEADY
        state_rew_ast = vals_node["exp"]
        if isinstance(state_rew_ast, str) and state_rew_ast in transient_defaults:
            reward_tr_var = state_rew_ast
    elif vop in ("Emin", "Emax"):
        accs = vals_node.get("accumulate", [])
        if "time" in accs:
            acc_mode = ACC_TIME
        elif "exit" in accs:
            acc_mode = ACC_EXIT
        elif "steps" in accs:
            acc_mode = ACC_STEPS

        rew_exp = vals_node["exp"]
        if isinstance(rew_exp, str) and rew_exp in transient_defaults:
            reward_tr_var = rew_exp
        state_rew_ast = rew_exp

        if "time-instant" in vals_node:
            t_v = try_eval_static(prep_raw(vals_node["time-instant"]), const_env)
            time_hi = float(t_v)
            if acc_mode == ACC_NONE:
                prop_kind = PROP_EXP_TIME_INSTANT
            else:
                prop_kind = PROP_EXP_CUM_TIME
                goal_ast = vals_node.get("reach", False)
        elif "step-instant" in vals_node:
            k_v = try_eval_static(prep_raw(vals_node["step-instant"]), const_env)
            step_bound = int(k_v)
            prop_kind = PROP_EXP_STEP_INSTANT
        elif "reach" in vals_node:
            goal_ast = vals_node["reach"]
            prop_kind = PROP_EXP_REACH
        else:
            raise ValueError(f"Unsupported E* property form in {prop_name}: {vals_node}")
    else:
        raise ValueError(f"Unsupported property value operator {vop!r} in {prop_name}")

    safe_bc = pool.compile_expr(prep_full(safe_ast))
    goal_bc = pool.compile_expr(prep_full(goal_ast))
    # For state reward expression:
    # - ACC_STEPS reads edge/dest reward transfers unless constant (e.g. exp=1 in exp_steps);
    #   keep state_rew_bc for ACC_TIME / ACC_EXIT / EXP_TIME_INSTANT / constant step rew!
    if acc_mode == ACC_STEPS and reward_tr_var is not None:
        # Check if location transient writer also sets reward_tr_var (usually empty, but handle gracefully!)
        if transient_aut_writes.get(reward_tr_var):
            state_rew_bc = pool.compile_expr(prep_full(state_rew_ast))
        else:
            state_rew_bc = pool.compile_expr(0)
    else:
        state_rew_bc = pool.compile_expr(prep_full(state_rew_ast))

    # 6. Compile automata, edges, and system.syncs
    # Map action strings -> action indices (-1 for silent)
    action_names: dict[str, int] = {}
    def get_act_id(name: str | None) -> int:
        if name is None:
            return -1
        if name not in action_names:
            action_names[name] = len(action_names)
        return action_names[name]

    steady_writers = set()
    compiled_edges: list[dict[str, Any]] = []
    aut_edge_lists: list[list[int]] = [[] for _ in automata]

    for ai, a in enumerate(automata):
        loc_map = aut_loc_idx[a["name"]]
        loc_var_idx = var_idx.get(aut_loc_var.get(ai, ""), -1)
        aut_lmap = local_var_idx.get(ai, {})
        def resolve_var_id(vname: str) -> int:
            return aut_lmap[vname] if vname in aut_lmap else global_var_idx[vname]
        for e in a.get("edges", []):
            eid = len(compiled_edges)
            aut_edge_lists[ai].append(eid)
            src_loc = loc_map[e["location"]]
            act_id = get_act_id(e.get("action"))
            guard_raw = e.get("guard", {}).get("exp", True)
            guard = prep_full(guard_raw)
            guard_bc = pool.compile_expr(guard, ai)
            pins = parse_const_pins_from_restrict_initial(guard, {})
            guard_key = sorted((resolve_var_id(k), v) for k, v in pins.items()
                               if -(2**31) <= v < 2**31)
            rate_raw = e.get("rate", {}).get("exp", 1) if "rate" in e else 1
            rate_bc = pool.compile_expr(prep_full(rate_raw), ai)

            dests_compiled = []
            static_probs = []
            for d in e.get("destinations", []):
                dst_loc = loc_map[d["location"]]
                prob_raw = d.get("probability", {}).get("exp", 1) if "probability" in d else 1
                prob = prep_full(prob_raw)
                mass_term = prob
                if (prop_kind in (PROP_STEADY, PROP_KILLED_PREFIX) and isinstance(prob, dict)
                        and prob.get("op") == "/" and prob["left"] == prob["right"]):
                    # The original division stays in the bytecode. Evaluation checks
                    # that the denominator excludes zero on every visited branch.
                    mass_term = 1
                static_probs.append(mass_term)
                prob_bc = pool.compile_expr(prob, ai)

                # Separate destination reward assignment (to reward_tr_var) vs state assignments
                edge_rew_raw: Any = 0
                if acc_mode == ACC_STEPS and reward_tr_var is None and not isinstance(state_rew_ast, str):
                    # Constant step reward like `exp: 1` -> handled via state_rew_bc = 1 in solver, edge rew 0
                    edge_rew_raw = 0
                by_index: dict[int, list[tuple[int, tuple[int, int]]]] = {}
                for asg in d.get("assignments", []):
                    ref = asg["ref"]
                    val_full = prep_full(asg["value"])
                    if ref in transient_defaults:
                        if reward_tr_var is not None and ref == reward_tr_var:
                            if prop_kind == PROP_STEADY:
                                if asg.get("index", 0) != 0:
                                    raise ValueError("unsupported indexed stationary impulse")
                                steady_writers.add((ai, act_id))
                            edge_rew_raw = val_full
                        continue
                    idx_group = int(asg.get("index", 0))
                    by_index.setdefault(idx_group, []).append((resolve_var_id(ref), pool.compile_expr(val_full, ai)))

                # Include location update in index 0 (or max index if loc changed)
                if loc_var_idx >= 0 and dst_loc != src_loc:
                    by_index.setdefault(0, []).append((loc_var_idx, pool.compile_expr(dst_loc, ai)))

                erew_bc = pool.compile_expr(edge_rew_raw, ai)
                batches = [by_index[k] for k in sorted(by_index)]
                dests_compiled.append({
                    "prob_bc": prob_bc,
                    "erew_bc": erew_bc,
                    "batches": batches,
                })

            normalized = (all(isinstance(p, (int, Fraction, Decimal)) and p >= 0 for p in static_probs)
                          and sum(map(Fraction, static_probs)) == 1)
            if prop_kind in (PROP_STEADY, PROP_KILLED_PREFIX) and not normalized:
                raise ValueError("unproved destination probability normalization")
            compiled_edges.append({
                "aut_idx": ai,
                "src_loc": src_loc,
                "act_id": act_id,
                "guard_bc": guard_bc,
                "guard_key": guard_key,
                "unit_mass": normalized,
                "rate_bc": rate_bc,
                "dests": dests_compiled,
            })

    syncs_compiled: list[list[int]] = []
    for s in j.get("system", {}).get("syncs", []):
        row = [get_act_id(act) for act in s["synchronise"]]
        if sum((ai, action) in steady_writers for ai, action in enumerate(row) if action >= 0) > 1:
            raise ValueError("conflicting stationary impulses in one synchronization")
        syncs_compiled.append(row)

    # 7. Serialize binary QIR2
    os.makedirs(os.path.dirname(os.path.abspath(out_qir_path)), exist_ok=True)
    with open(out_qir_path, "wb") as f:
        f.write(QIR_MAGIC)
        use_var_bounds = 1 if var_bound is not None else 0
        has_tr_state_rew = 1 if (acc_mode != ACC_NONE or prop_kind == PROP_EXP_TIME_INSTANT) else 0
        f.write(struct.pack(
            "<IIIIIIIIIIIIIdd",
            model_type,
            prop_kind,
            is_max,
            filter_op,
            acc_mode,
            has_time_lower,
            use_var_bounds,
            len(var_specs),
            len(automata),
            len(init_states),
            len(compiled_edges),
            len(syncs_compiled),
            step_bound,
            time_lo,
            time_hi,
        ))
        # Exact [lo, hi] for time_hi & time_lo in case non-dyadic
        time_hi_frac = try_eval_static(prep_raw(vals_node.get("time-instant", vals_node.get("exp", {}).get("time-bounds", {}).get("upper", 0.0) if isinstance(vals_node.get("exp"), dict) else 0.0)), const_env)
        if time_hi_frac is None:
            t_lo_intv = (time_hi, time_hi)
        else:
            t_lo_intv = fraction_to_interval(Fraction(time_hi_frac))
        f.write(struct.pack("<dd", t_lo_intv[0], t_lo_intv[1]))

        # Root bytecode spans: safe, goal, state_rew
        for off, ln in (safe_bc, goal_bc, state_rew_bc):
            f.write(struct.pack("<II", off, ln))

        # Bytecode pool & const intervals
        f.write(struct.pack("<II", len(pool.const_intervals), len(pool.words)))
        for cl, ch in pool.const_intervals:
            f.write(struct.pack("<dd", cl, ch))
        if pool.words:
            f.write(struct.pack(f"<{len(pool.words)}I", *pool.words))

        # Variables
        for vs in var_specs:
            f.write(struct.pack("<Bqqq", 1 if vs["is_bounded"] else 0, vs["lo"], vs["hi"], vs["init_vals"][0] if vs["init_vals"] else vs["lo"]))

        # Automata location var mapping (-1 if 1-loc)
        for ai in range(len(automata)):
            lv = var_idx[aut_loc_var[ai]] if ai in aut_loc_var else -1
            f.write(struct.pack("<i", lv))

        # Initial states
        n_vars = len(var_specs)
        for st in init_states:
            f.write(struct.pack(f"<{n_vars}i", *st))

        # Edges
        for e in compiled_edges:
            f.write(struct.pack(
                "<iiiIIIIII",
                e["aut_idx"],
                e["src_loc"],
                e["act_id"],
                e["guard_bc"][0], e["guard_bc"][1],
                e["rate_bc"][0], e["rate_bc"][1],
                len(e["dests"]),
                int(e["unit_mass"]),
            ))
            f.write(struct.pack("<I", len(e["guard_key"])))
            for var, value in e["guard_key"]:
                f.write(struct.pack("<Ii", var, value))
            for d in e["dests"]:
                f.write(struct.pack(
                    "<IIIII",
                    d["prob_bc"][0], d["prob_bc"][1],
                    d["erew_bc"][0], d["erew_bc"][1],
                    len(d["batches"]),
                ))
                for batch in d["batches"]:
                    f.write(struct.pack("<I", len(batch)))
                    for v_id, (ao, al) in batch:
                        f.write(struct.pack("<III", v_id, ao, al))

        # Sync tuples
        n_aut = len(automata)
        for srow in syncs_compiled:
            f.write(struct.pack(f"<{n_aut}i", *srow))

    return {
        "model_type": jtype_str,
        "prop_name": prop_name,
        "prop_kind": prop_kind,
        "n_vars": len(var_specs),
        "n_automata": len(automata),
        "n_init": len(init_states),
        "n_edges": len(compiled_edges),
        "n_syncs": len(syncs_compiled),
        "n_consts": len(pool.const_intervals),
        "bc_words": len(pool.words),
        "time_hi": time_hi,
        "threshold_cmp": str(threshold_cmp) if threshold_cmp else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jani")
    ap.add_argument("out_qir")
    ap.add_argument("--prop", required=True)
    ap.add_argument("--const", action="append", default=[], help="key=value override")
    ap.add_argument("--var-bound", type=int, default=None)
    args = ap.parse_args()

    consts: dict[str, Any] = {}
    for kv in args.const:
        k, v = kv.split("=", 1)
        consts[k.strip()] = parse_const_value(v)

    info = compile_jani_to_qir(args.jani, args.out_qir, args.prop, consts, args.var_bound)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
