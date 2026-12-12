"""Synthesize finite scalar predictors as transition-closed covers."""
from itertools import combinations
from pathlib import Path
from ctypes import CDLL, c_char_p, c_void_p
from importlib.resources import files
from platform import system
import json

ROOT = Path(__file__).resolve().parent


def alternatives(values):
    return "(or " + " ".join(values) + ")"


def encode(outputs, next_state, labels, tolerance, disjoint=False):
    # Every plant state listed here is reachable. Centers are unrestricted reals.
    lines = ["(set-logic QF_LRA)", "(declare-const eps Real)",
             "(assert (>= eps 0))", f"(assert {tolerance})"]
    def member(x, k):
        return f"m_{x}_{k}"
    for k in range(labels):
        lines.append(f"(declare-const center_{k} Real)")
        for x in range(len(outputs)):
            lines.append(f"(declare-const {member(x,k)} Bool)")
    for x, (low, high) in enumerate(outputs):
        lines.append("(assert " + alternatives(member(x,k) for k in range(labels)) + ")")
        for k in range(labels):
            lines.append(f"(assert (=> {member(x,k)} (and (<= (- {high} eps) center_{k}) (<= center_{k} (+ {low} eps)))))")
        if disjoint:
            for a,b in combinations(range(labels),2):
                lines.append(f"(assert (not (and {member(x,a)} {member(x,b)})))")
    for k in range(labels):
        for u in range(len(next_state[0])):
            targets = []
            for t in range(labels):
                clauses = [f"(=> {member(x,k)} {member(next_state[x][u],t)})"
                           for x in range(len(outputs))]
                targets.append("(and " + " ".join(clauses) + ")")
            lines.append("(assert " + alternatives(targets) + ")")
    return "\n".join(lines + ["(check-sat)", ""])


def run_z3(script):
    library = CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
    for name, args, result in [
        ("Z3_mk_config", [], c_void_p), ("Z3_mk_context", [c_void_p], c_void_p),
        ("Z3_del_config", [c_void_p], None), ("Z3_del_context", [c_void_p], None),
        ("Z3_eval_smtlib2_string", [c_void_p,c_char_p], c_char_p)]:
        func = getattr(library,name)
        func.argtypes, func.restype = args,result
    cfg = library.Z3_mk_config()
    ctx = library.Z3_mk_context(cfg)
    library.Z3_del_config(cfg)
    try:
        return library.Z3_eval_smtlib2_string(ctx,script.encode()).decode().strip()
    finally:
        library.Z3_del_context(ctx)


def main():
    cases = [
        ("one_below_one", 1, "(< eps 1)", False, "unsat"),
        ("one_at_one", 1, "(= eps 1)", False, "sat"),
        ("two_below_half", 2, "(< (* 2 eps) 1)", False, "unsat"),
        ("two_at_half", 2, "(= (* 2 eps) 1)", False, "sat"),
        ("partition_two_at_half", 2, "(= (* 2 eps) 1)", True, "unsat"),
        ("three_at_zero", 3, "(= eps 0)", False, "sat")]
    outputs = [(0,0),(1,1),(2,2)]
    transitions = [(0,1),(0,2),(1,2)]
    scripts = [(name,encode(outputs,transitions,k,eps,disjoint),expected)
               for name,k,eps,disjoint,expected in cases]
    step = """(set-logic QF_LRA)
(declare-const m Real) (declare-const r Real) (declare-const i Real)
(declare-const x Real) (declare-const u Real) (declare-const eps Real)
(define-fun clip ((y Real) (b Real)) Real (ite (< y 0) 0 (ite (> y b) b y)))
(assert (and (<= 0 r m) (<= 0 i (- m r)) (<= i x (+ i r))
             (or (= u (- 1)) (= u 1)) (<= r (* 2 eps))))
(define-fun xn () Real (clip (+ x u) m))
(define-fun j () Real (clip (+ i u) (- m r)))
(define-fun y () Real (+ j (/ r 2)))
(assert (not (and (<= j xn (+ j r)) (<= (- xn eps) y (+ xn eps)))))
(check-sat)
"""
    scripts.append(("arbitrary_capacity_invariant",step,"unsat"))
    results = {}
    for name,script,expected in scripts:
        (ROOT/"smt"/(name+".smt2")).write_text(script)
        results[name] = run_z3(script)
        if results[name] != expected:
            raise RuntimeError((name,expected,results[name]))
    (ROOT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
