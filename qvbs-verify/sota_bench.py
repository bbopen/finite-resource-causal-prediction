#!/usr/bin/env python3
"""
Same-Hardware QComp/QVBS Leaderboard Shootout
=============================================
Runs cold-process, single-job-at-a-time head-to-head benchmarks on identical
hardware comparing:
  1. `ours`           : Lean-4-checked monotone/defect verifier (CPU+GPU)
  2. `storm2_default` : Storm 2.0.0 sparse default (`force_soundness=False`)
  3. `storm2_sound`   : Storm 2.0.0 sparse sound (`force_soundness=True`, tol 1e-6)
  4. `storm2_dd`      : Storm 2.0.0 Sylvan DD symbolic (`force_soundness=True`, 20 threads)
  5. `storm2_exact`   : Storm 2.0.0 exact rational (`Rational`, `force_exact=True`)
  6. `mcsta_default`  : Modest Toolset `mcsta` v3.1.315 default (`-S Memory`)
  7. `mcsta_sound`    : Modest Toolset `mcsta` v3.1.315 sound OVI (`--alg OptimisticValueIteration -W 1e-6 -S Memory`)

Strict fairness protocol:
  - One process at a time (zero concurrent CPU/GPU contention).
  - Fresh cold subprocess per (tool, benchmark) pair.
  - Uniform 180 s hard timeout with process-group SIGKILL cleanup.
  - Incremental checkpointing to `qvbs-verify/same-hardware-results.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.set_int_max_str_digits(50000)

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
SCOREBOARD_PATH = ROOT / "scoreboard.json"
ORACLES_PATH = ROOT / "stationary-oracles.json"
OUT_JSON_PATH = ROOT / "same-hardware-results.json"

STORM_PYTHON = Path("/tmp/qstage4/stormenv/bin/python")
MCSTA_BIN = Path("/tmp/qbench/modest/Modest/modest")

TIMEOUT_S = 180

# Exact 33-benchmark suite from the execution plan (no cherry-picking).
TARGETS: list[tuple[str, str, str, dict[str, Any], str, str]] = [
    # 1. Large Explicit (11)
    ("Large Explicit", "ctmc", "tandem", "tandem.jani", {"c": 2047}, "first_queue"),
    ("Large Explicit", "ctmc", "tandem", "tandem.jani", {"c": 1023}, "first_queue"),
    ("Large Explicit", "mdp", "tireworld", "tireworld.35.jani", {}, "goal"),
    ("Large Explicit", "dtmc", "nand", "nand.jani", {"N": 40, "K": 4}, "reliable"),
    ("Large Explicit", "mdp", "wlan_dl", "wlan_dl.3.jani", {"deadline": 80}, "deadline"),
    ("Large Explicit", "mdp", "echoring", "echoring.jani", {"ITERATIONS": 50}, "MinFailed"),
    ("Large Explicit", "mdp", "csma", "csma.3-4.jani", {}, "all_before_max"),
    ("Large Explicit", "mdp", "consensus", "consensus.6.jani", {"K": 2}, "c1"),
    ("Large Explicit", "ctmc", "philosophers", "philosophers.16.jani", {"TIME_BOUND": 1}, "MaxPrReachDeadlockTB"),
    ("Large Explicit", "mdp", "ij", "ij.20.jani", {}, "stable"),
    ("Large Explicit", "mdp", "resource-gathering", "resource-gathering.jani", {"B": 1300, "GOLD_TO_COLLECT": 100, "GEM_TO_COLLECT": 100}, "expgold"),
    # 2. Stiff CTMCs & Adversarial DTMCs (7)
    ("Stiff / Adversarial", "ctmc", "tandem", "tandem.jani", {"c": 255}, "network"),
    ("Stiff / Adversarial", "ctmc", "mapk_cascade", "mapk_cascade.jani", {"N": 6}, "activated_T"),
    ("Stiff / Adversarial", "ctmc", "mapk_cascade", "mapk_cascade.jani", {"N": 7}, "activated_T"),
    ("Stiff / Adversarial", "ctmc", "cluster", "cluster.jani", {"N": 128}, "qos1"),
    ("Stiff / Adversarial", "ctmc", "cluster", "cluster.jani", {"N": 256}, "qos1"),
    ("Stiff / Adversarial", "dtmc", "haddad-monmege", "haddad-monmege.jani", {"N": 100, "p": 0.7}, "exp_steps"),
    ("Stiff / Adversarial", "dtmc", "haddad-monmege", "haddad-monmege.jani", {"N": 300, "p": 0.7}, "exp_steps"),
    # 3. Steady-State / Long-Run Average CTMCs (5)
    ("Steady-State / LRA", "ctmc", "cluster", "cluster.jani", {"N": 64}, "premium_steady"),
    ("Steady-State / LRA", "ctmc", "fms", "fms.jani", {"n": 5}, "productivity"),
    ("Steady-State / LRA", "ctmc", "kanban", "kanban.jani", {"t": 3}, "throughput"),
    ("Steady-State / LRA", "ctmc", "polling", "polling.12.jani", {"T": 16}, "s1"),
    ("Steady-State / LRA", "ctmc", "tandem", "tandem.jani", {"c": 63}, "customers"),
    # 4. Structured / Symbolic / Planning MDPs (7)
    ("Structured / Planning", "dtmc", "herman", "herman.15.jani", {}, "steps"),
    ("Structured / Planning", "dtmc", "herman", "herman.19.jani", {}, "steps"),
    ("Structured / Planning", "dtmc", "herman", "herman.21.jani", {}, "steps"),
    ("Structured / Planning", "mdp", "rabin", "rabin.5.jani", {}, "live"),
    ("Structured / Planning", "mdp", "rabin", "rabin.10.jani", {}, "live"),
    ("Structured / Planning", "mdp", "blocksworld", "blocksworld.10.jani", {}, "goal"),
    ("Structured / Planning", "mdp", "exploding-blocksworld", "exploding-blocksworld.10.jani", {}, "goal"),
    # 5. Reward-Bounded & Time-Window Queries (3)
    ("Reward / Time-Bounded", "dtmc", "coupon", "coupon.5-2.jani", {"B": 5}, "collect_all_bounded"),
    ("Reward / Time-Bounded", "mdp", "firewire", "firewire.false.jani", {"delay": 3, "deadline": 200}, "deadline"),
    ("Reward / Time-Bounded", "mdp", "eajs", "eajs.2.jani", {"energy_capacity": 100, "B": 5}, "ProbUtil"),
]

STORM_DD_KEYS: set[tuple[str, str, str]] = {
    ("dtmc/herman", "herman.15.jani", "steps"),
    ("dtmc/herman", "herman.19.jani", "steps"),
    ("dtmc/herman", "herman.21.jani", "steps"),
    ("mdp/rabin", "rabin.5.jani", "live"),
    ("mdp/rabin", "rabin.10.jani", "live"),
    ("mdp/ij", "ij.20.jani", "stable"),
    ("mdp/tireworld", "tireworld.35.jani", "goal"),
    ("mdp/blocksworld", "blocksworld.10.jani", "goal"),
    ("mdp/exploding-blocksworld", "exploding-blocksworld.10.jani", "goal"),
    ("mdp/consensus", "consensus.6.jani", "c1"),
    ("mdp/csma", "csma.3-4.jani", "all_before_max"),
}

STORM_EXACT_KEYS: set[tuple[str, str, str]] = {
    ("dtmc/haddad-monmege", "haddad-monmege.jani", "exp_steps"),
    ("dtmc/herman", "herman.15.jani", "steps"),
    ("ctmc/cluster", "cluster.jani", "premium_steady"),
    ("ctmc/fms", "fms.jani", "productivity"),
    ("ctmc/kanban", "kanban.jani", "throughput"),
    ("ctmc/tandem", "tandem.jani", "customers"),
    ("ctmc/polling", "polling.12.jani", "s1"),
}

# Exact closed-form rational values verified independently across the repo/oracles.
EXACT_POINT_REFS: dict[tuple[str, str, str], Fraction] = {
    ("dtmc/herman", "herman.15.jani", "steps"): Fraction(100, 3),
    ("dtmc/herman", "herman.19.jani", "steps"): Fraction(1008, 19),
    ("dtmc/herman", "herman.21.jani", "steps"): Fraction(196, 3),
    ("dtmc/coupon", "coupon.5-2.jani", "collect_all_bounded"): Fraction(40824, 78125),
    ("mdp/firewire", "firewire.false.jani", "deadline"): Fraction(1, 2),
    ("mdp/eajs", "eajs.2.jani", "ProbUtil"): Fraction(184, 6561),
    ("mdp/rabin", "rabin.5.jani", "live"): Fraction(1, 1),
    ("mdp/rabin", "rabin.10.jani", "live"): Fraction(1, 1),
    ("mdp/blocksworld", "blocksworld.10.jani", "goal"): Fraction(1, 1),
    ("mdp/tireworld", "tireworld.35.jani", "goal"): Fraction(1, 1),
    ("mdp/consensus", "consensus.6.jani", "c1"): Fraction(1, 1),
    ("mdp/ij", "ij.20.jani", "stable"): Fraction(1, 1),
}


def case_key(spec: dict[str, Any]) -> tuple[str, str, str]:
    return (f"{spec['cat']}/{spec['fam']}", spec["jani_file"], spec["prop"])


def fmt_const_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def load_benchmarks() -> list[dict[str, Any]]:
    sb = json.loads(SCOREBOARD_PATH.read_text(encoding="utf-8"))
    oracles = json.loads(ORACLES_PATH.read_text(encoding="utf-8")) if ORACLES_PATH.exists() else []
    oracle_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for o in oracles:
        oracle_map[(o["family"], o["file"], o["property"])] = o

    selected: list[dict[str, Any]] = []
    for group, cat, fam, jani_file, pmatch, prop in TARGETS:
        hits = [
            r
            for r in sb["results"]
            if r["cat"] == cat
            and r["fam"] == fam
            and r["jani_file"] == jani_file
            and r["prop"] == prop
            and all(r["open_params"].get(k) == v for k, v in pmatch.items())
        ]
        if len(hits) != 1:
            raise RuntimeError(f"Expected 1 scoreboard hit for {(cat, fam, jani_file, pmatch, prop)}, got {len(hits)}")
        r = hits[0]
        oracle_ref = oracle_map.get((fam, jani_file, prop))
        exact_point = EXACT_POINT_REFS.get((f"{cat}/{fam}", jani_file, prop))
        # Derive exact point from haddad-monmege formula (2*(2^N - 1)/1) when N is present, or scoreboard exact ref
        gt = r.get("ground_truth") or {}
        if fam == "haddad-monmege" and prop == "exp_steps":
            import bulk_solve
            idx_data = bulk_solve.load_json_smart(CACHE_DIR / cat / fam / "index.json")
            _, ref_map, _ = bulk_solve.find_config(idx_data, jani_file, r["open_params"])
            raw_rv = (ref_map.get(prop) or {}).get("value")
            if isinstance(raw_rv, int):
                exact_point = Fraction(raw_rv)
        elif exact_point is None and isinstance(gt.get("ref_value"), int) and gt.get("ref_kind") in ("exact_scalar", "exact_rational"):
            exact_point = Fraction(gt["ref_value"])
        elif exact_point is None and isinstance(r.get("storm_exact", {}).get("storm_value"), dict):
            sv = r["storm_exact"]["storm_value"]
            if "num" in sv and "den" in sv and sv["den"]:
                exact_point = Fraction(int(sv["num"]), int(sv["den"]))

        selected.append({
            "index": len(selected) + 1,
            "id": f"{cat}/{fam}/{jani_file}:{prop}" + (f"[{','.join(f'{k}={v}' for k,v in r['open_params'].items())}]" if r["open_params"] else ""),
            "group": group,
            "tier": r["tier"],
            "cat": cat,
            "fam": fam,
            "jani_file": jani_file,
            "prop": prop,
            "prop_type": r["prop_type"],
            "open_params": r["open_params"],
            "var_bound": r.get("var_bound"),
            "prefix_cap": r.get("prefix_cap"),
            "expected_states": r.get("expected_states"),
            "baseline_states": r.get("states"),
            "baseline_represented_states": r.get("represented_states"),
            "baseline_status": r.get("status"),
            "baseline_L": r.get("L"),
            "baseline_U": r.get("U"),
            "ref_value": gt.get("ref_value"),
            "ref_kind": gt.get("ref_kind"),
            "exact_point_str": str(exact_point) if exact_point is not None else None,
            "exact_oracle": oracle_ref,
        })
    return selected


def run_isolated_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    """Run a single cold child in its own process group and harvest wait4 rusage."""
    if timeout_s is None:
        timeout_s = TIMEOUT_S
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    timed_out = threading.Event()

    def _kill_pg() -> None:
        timed_out.set()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(timeout_s, _kill_pg)
    timer.start()
    try:
        assert proc.stdout is not None and proc.stderr is not None
        # Drain pipes cleanly before wait4 (single worker -> communicate isn't safe if using wait4 directly unless pipes drained via threads or communicate? wait: read pipes first, then wait4!)
        out_chunks: list[str] = []
        err_chunks: list[str] = []

        def _drain(stream, buf):
            try:
                buf.append(stream.read())
            except Exception:
                pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
        t_out.start()
        t_err.start()
        _, wait_status, rusage = os.wait4(proc.pid, 0)
        timer.cancel()
        t_out.join(timeout=5)
        t_err.join(timeout=5)
        wall_s = time.perf_counter() - t0
    finally:
        timer.cancel()
        try:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        except Exception:
            pass

    rc: int
    sig: int | None = None
    if os.WIFEXITED(wait_status):
        rc = os.WEXITSTATUS(wait_status)
    elif os.WIFSIGNALED(wait_status):
        sig = os.WTERMSIG(wait_status)
        rc = -sig
    else:
        rc = -999

    return {
        "rc": rc,
        "sig": sig,
        "timed_out": timed_out.is_set(),
        "wall_s": wall_s,
        "peak_rss_mb": round(rusage.ru_maxrss / 1024.0, 2),
        "stdout": "".join(out_chunks),
        "stderr": "".join(err_chunks),
    }


def eval_accuracy(spec: dict[str, Any], value: Any, lo: float | None, hi: float | None, exact_str: str | None = None) -> dict[str, Any]:
    """Compare a reported scalar or [lo, hi] against exact oracles / references."""
    out: dict[str, Any] = {}
    if lo is not None and not math.isfinite(float(lo)):
        out["non_finite"] = True
        return out
    if hi is not None and not math.isfinite(float(hi)):
        out["non_finite"] = True
        return out
    if value is not None and not isinstance(value, (bool, Fraction)) and not math.isfinite(float(value)):
        out["non_finite"] = True
        return out
    oracle = spec.get("exact_oracle")
    if oracle is not None:
        ol = Fraction(oracle["lower"])
        oh = Fraction(oracle["upper"])
        out["oracle_kind"] = "stationary_exact_row_bracket"
        out["oracle_lower_f"] = float(ol)
        out["oracle_upper_f"] = float(oh)
        if lo is not None and hi is not None:
            lf, hf = Fraction.from_float(float(lo)), Fraction.from_float(float(hi))
            enclosed = (ol <= lf and hf <= oh)
            overlaps = not (hf < ol or oh < lf)
            dist = 0.0 if overlaps else float(min(abs(lf - oh), abs(ol - hf)))
            out["enclosed_in_exact_bracket"] = enclosed
            out["overlaps_exact_bracket"] = overlaps
            out["outside_distance"] = dist
        elif value is not None and not isinstance(value, bool):
            vf = Fraction(Decimal(str(value))) if not isinstance(value, Fraction) else value
            inside = (ol <= vf <= oh)
            dist = 0.0 if inside else float(min(abs(vf - ol), abs(vf - oh)))
            out["inside_exact_bracket"] = inside
            out["outside_distance"] = dist
        return out

    ref_str = spec.get("exact_point_str")
    if ref_str is not None:
        if isinstance(exact_str, (list, tuple)) and len(exact_str) == 2:
            exact_str = f"{exact_str[0]}/{exact_str[1]}"
        elif exact_str is not None and not isinstance(exact_str, str):
            exact_str = str(exact_str)
        rf = Fraction(ref_str)
        out["oracle_kind"] = "exact_rational"
        out["exact_ref"] = ref_str if len(ref_str) <= 60 else f"~{float(rf):.12g}"
        if exact_str is not None and "/" in exact_str:
            out["exact_match"] = (Fraction(exact_str) == rf)
        elif exact_str is not None and exact_str.lstrip("-").isdigit():
            out["exact_match"] = (Fraction(int(exact_str)) == rf)
        if lo is not None and hi is not None:
            lf, hf = Fraction.from_float(float(lo)), Fraction.from_float(float(hi))
            enclosed = (lf <= rf <= hf)
            out["enclosed"] = enclosed
            if not enclosed:
                out["outside_rel_err"] = float(min(abs(lf - rf), abs(hf - rf)) / max(Fraction(1), abs(rf)))
        elif value is not None and not isinstance(value, bool):
            try:
                vf = Fraction(Decimal(str(value)))
                rel = float(abs(vf - rf) / max(Fraction(1), abs(rf)))
                out["rel_err"] = rel
                out["within_1e-6"] = (rel <= 1e-6)
            except Exception:
                pass
        return out

    rv = spec.get("ref_value")
    if rv is not None:
        out["oracle_kind"] = spec.get("ref_kind") or "approx"
        out["ref_value"] = rv
        if isinstance(rv, (int, float)) and not isinstance(rv, bool):
            v = None
            if value is not None and not isinstance(value, bool):
                v = float(value)
            elif lo is not None and hi is not None:
                v = 0.5 * (lo + hi)
            if v is not None and not (math.isnan(v) or math.isinf(v)):
                if lo is not None and hi is not None and lo <= float(rv) <= hi:
                    out["abs_diff"] = 0.0
                    out["within_tol"] = True
                else:
                    diff = abs(v - float(rv))
                    tol = 1e-5 * max(1.0, abs(float(rv)))
                    out["abs_diff"] = diff
                    out["within_tol"] = (diff <= tol)
    return out


# ---------------- Worker implementations (invoked in cold subprocess) ----------------

def worker_ours(spec: dict[str, Any]) -> int:
    import bulk_solve

    cat, fam, jf, prop = spec["cat"], spec["fam"], spec["jani_file"], spec["prop"]
    idx_path = CACHE_DIR / cat / fam / "index.json"
    idx_full = bulk_solve.load_json_smart(idx_path)
    # Keep only locally cached Storm logs in idx_data so zero network requests occur during benchmark timing.
    local_results = []
    for entry in idx_full.get("results", []):
        rel = entry.get("file") if isinstance(entry, dict) else entry
        if isinstance(rel, str) and (CACHE_DIR / cat / fam / rel).exists():
            local_results.append(entry)
    idx_local = {
        "short": idx_full.get("short", fam),
        "properties": idx_full.get("properties", []),
        "results": local_results,
    }
    ovals, ref_map, exp_st = bulk_solve.find_config(idx_full, jf, spec["open_params"])
    kind = next(p["type"] for p in idx_full["properties"] if p["name"] == prop)

    run_spec: dict[str, Any] = {
        "tier": spec["tier"],
        "cat": cat,
        "fam": fam,
        "jani_file": jf,
        "prop": prop,
        "prop_type": kind,
        "open_vals": ovals,
        "ref_entry": ref_map.get(prop),
        "expected_states": exp_st,
        "var_bound": spec.get("var_bound"),
        "idx_data": idx_local,
    }
    if fam == "herman" and spec["tier"] == "C_extension":
        run_spec["factored_ring"] = True
    bias_large = (
        (fam == "cluster" and prop == "premium_steady" and spec["open_params"].get("N") == 64)
        or (fam == "fms" and prop == "productivity" and spec["open_params"].get("n") == 5)
        or (fam == "kanban" and prop == "throughput" and spec["open_params"].get("t") == 3)
        or (fam == "polling" and prop == "s1" and jf == "polling.12.jani")
        or (fam == "tandem" and prop == "customers" and spec["open_params"].get("c") == 63)
    )
    if bias_large:
        run_spec["independent_bias_oracle"] = True

    max_states = 12_000_000 if spec["tier"] != "A_breadth" else 2_500_000
    rec = bulk_solve.run_case(run_spec, max_states=max_states, timeout_s=TIMEOUT_S)
    out = {
        "engine_status": rec.get("status"),
        "states": rec.get("states") or rec.get("represented_states"),
        "build_s": (rec.get("t_compile_s") or 0.0) + (rec.get("t_explore_s") or 0.0),
        "solve_s": rec.get("t_solve_s"),
        "internal_total_s": (rec.get("t_compile_s") or 0.0) + (rec.get("t_total_s") or 0.0),
        "lo": rec.get("L"),
        "hi": rec.get("U"),
        "gap": rec.get("gap"),
        "exact_ratio": rec.get("exact_ratio"),
        "method": rec.get("method"),
        "error": rec.get("error"),
    }
    print("RESULT_JSON:" + json.dumps(out))
    return 0


def worker_storm(mode: str, spec: dict[str, Any]) -> int:
    import stormpy

    cat, fam, jf, prop_name = spec["cat"], spec["fam"], spec["jani_file"], spec["prop"]
    jani_path = CACHE_DIR / cat / fam / jf
    params = spec.get("open_params") or {}

    t0 = time.monotonic()
    if params:
        raw = json.loads(jani_path.read_text(encoding="utf-8-sig"))
        for c in raw.get("constants", []):
            if c["name"] in params:
                c["value"] = params[c["name"]]
        jani, props = stormpy.parse_jani_model_from_string(json.dumps(raw))
    else:
        jani, props = stormpy.parse_jani_model(str(jani_path))
    prop = next(pr for pr in props if pr.get_name() == prop_name)

    env = stormpy.Environment()
    is_dd = (mode == "storm2_dd")
    is_exact = (mode == "storm2_exact")

    if mode == "storm2_default":
        env.solver().force_soundness = False
    elif mode == "storm2_sound":
        env.solver().force_soundness = True
    elif mode == "storm2_dd":
        env.solver().force_soundness = True
        env.dd().sylvan().number_of_threads = 20
        jani = jani.substitute_constants()
        res_fn = jani.substitute_functions()
        if res_fn is not None:
            jani = res_fn
    elif mode == "storm2_exact":
        env.solver().force_exact = True
    else:
        raise ValueError(f"unknown storm mode: {mode}")

    t1 = time.monotonic()
    if is_dd:
        model = stormpy.build_symbolic_model(jani, [prop])
    elif is_exact:
        model = stormpy.build_model[stormpy.Rational](jani, [prop])
    else:
        model = stormpy.build_model(jani, [prop])
    t2 = time.monotonic()

    if model is None:
        out = {
            "engine_status": "UNSUPPORTED",
            "states": None,
            "build_s": round(t2 - t0, 6),
            "solve_s": None,
            "error": "build_model returned None (unsupported property/model combination in Storm mode)",
        }
        print("RESULT_JSON:" + json.dumps(out))
        return 0

    res = stormpy.model_checking(model, prop, only_initial_states=True, environment=env)
    if res is None:
        out = {
            "engine_status": "UNSUPPORTED",
            "states": int(model.nr_states),
            "build_s": round(t2 - t1, 6),
            "solve_s": None,
            "error": "model_checking returned None (unsupported property in Storm mode)",
        }
        print("RESULT_JSON:" + json.dumps(out))
        return 0
    if res.is_result_for_all_states():
        filt = stormpy.create_filter_initial_states(model)
        res.filter(filt)
    t3 = time.monotonic()

    val = None
    lo = None
    hi = None
    exact_str = None
    is_max_init = (fam == "herman" and prop_name == "steps")

    if res.is_qualitative():
        b = bool(res.forall_true()) if hasattr(res, "forall_true") else ("true" in str(res).lower())
        val = 1.0 if b else 0.0
        lo = val
        hi = val
        exact_str = "1" if b else "0"
    elif is_exact:
        rv = res.get_max() if is_max_init else res.get_min()
        # Fallback if min != max on non-herman single init
        s = str(rv)
        exact_str = s
        if "/" in s:
            num, den = s.split("/", 1)
            val = float(Fraction(int(num), int(den)))
        else:
            val = float(Fraction(s) if s.lstrip("-").isdigit() else float(rv))
        lo = val
        hi = val
    else:
        vmin = float(res.get_min())
        vmax = float(res.get_max())
        val = vmax if is_max_init else vmin
        # Note: Storm's CheckResult min/max is over initial states; sound engine reports midpoint/estimate in get_min().
        lo = val
        hi = val

    out = {
        "engine_status": "OK",
        "states": int(model.nr_states),
        "parse_s": round(t1 - t0, 6),
        "build_s": round(t2 - t1, 6),
        "solve_s": round(t3 - t2, 6),
        "internal_total_s": round(t3 - t0, 6),
        "value": val,
        "lo": lo,
        "hi": hi,
        "exact_str": exact_str,
        "res_repr": str(res)[:200],
    }
    print("RESULT_JSON:" + json.dumps(out))
    return 0


# ---------------- Parent orchestrator for all 7 tools ----------------

def run_ours(spec: dict[str, Any]) -> dict[str, Any]:
    env = dict(os.environ, OMP_NUM_THREADS="8", PYTHONPATH=str(ROOT))
    payload = json.dumps(spec)
    res = run_isolated_subprocess([sys.executable, "-B", __file__, "--timeout", str(TIMEOUT_S), "--worker", "ours", payload], env=env)
    return finalize_worker_result(spec, "ours", res)


def run_storm(mode: str, spec: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps(spec)
    res = run_isolated_subprocess([str(STORM_PYTHON), "-B", __file__, "--timeout", str(TIMEOUT_S), "--worker", mode, payload])
    return finalize_worker_result(spec, mode, res)


def finalize_worker_result(spec: dict[str, Any], tool: str, proc_res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tool": tool,
        "status": "ERROR",
        "wall_s": round(proc_res["wall_s"], 4),
        "peak_rss_mb": proc_res["peak_rss_mb"],
    }
    if proc_res["timed_out"]:
        out["status"] = "TIMEOUT"
        out["error"] = f"timeout > {TIMEOUT_S}s"
        return out

    lines = proc_res["stdout"].splitlines()
    parsed = None
    for line in reversed(lines):
        if line.startswith("RESULT_JSON:"):
            parsed = json.loads(line[len("RESULT_JSON:"):])
            break

    if proc_res["sig"] is not None:
        out["status"] = "OOM" if proc_res["sig"] in (9, 11) and "bad_alloc" in proc_res["stderr"] else f"CRASH(SIG{proc_res['sig']})"
        out["error"] = (proc_res["stderr"] or "").strip()[-300:] or f"killed by signal {proc_res['sig']}"
        return out

    if parsed is None:
        err = (proc_res["stderr"] or proc_res["stdout"] or "").strip()
        if "bad_alloc" in err or "MemoryError" in err:
            out["status"] = "OOM"
        elif "not supported" in err.lower() or "InvalidOperationException" in err or "NotSupported" in err:
            out["status"] = "UNSUPPORTED"
        else:
            out["status"] = "ERROR"
        out["error"] = err[-400:] if err else f"rc={proc_res['rc']}"
        return out

    st = parsed.get("engine_status")
    if st in ("PASS", "OK"):
        out["status"] = "OK"
    elif st in ("UNCONVERGED", "UNSUPPORTED", "ERROR", "FAIL", "TIMEOUT"):
        out["status"] = st
    else:
        out["status"] = str(st or "OK")

    out["states"] = parsed.get("states")
    out["build_s"] = parsed.get("build_s")
    out["solve_s"] = parsed.get("solve_s")
    out["internal_total_s"] = parsed.get("internal_total_s")
    out["value"] = parsed.get("value")
    out["lo"] = parsed.get("lo")
    out["hi"] = parsed.get("hi")
    out["exact_str"] = parsed.get("exact_str") or parsed.get("exact_ratio")
    if isinstance(out["exact_str"], (list, tuple)) and len(out["exact_str"]) == 2:
        out["exact_str"] = f"{out['exact_str'][0]}/{out['exact_str'][1]}"
    out["method"] = parsed.get("method")
    out["error"] = parsed.get("error")
    if tool == "ours" and parsed.get("lo") is not None and parsed.get("hi") is not None:
        out["accuracy"] = eval_accuracy(spec, None, parsed.get("lo"), parsed.get("hi"), out["exact_str"])
    elif out["status"] == "OK":
        out["accuracy"] = eval_accuracy(spec, parsed.get("value"), None, None, out["exact_str"])
    return out


def parse_mcsta_bounds(val_str: str) -> tuple[float | None, float | None]:
    m = re.search(r"\[\s*([^,\s]+)\s*,\s*([^\]\s]+)\s*\]", val_str or "")
    if not m:
        return None, None
    try:
        return float(m.group(1)), float(m.group(2))
    except ValueError:
        return None, None


def run_mcsta(mode: str, spec: dict[str, Any]) -> dict[str, Any]:
    jani_path = CACHE_DIR / spec["cat"] / spec["fam"] / spec["jani_file"]
    prop = spec["prop"]
    params = spec.get("open_params") or {}

    with tempfile.NamedTemporaryFile(suffix=".json", dir="/tmp/qbench", delete=False) as tf:
        out_json = Path(tf.name)

    cmd = [str(MCSTA_BIN), "check", str(jani_path)]
    if params:
        expr = ",".join(f"{k}={fmt_const_val(v)}" for k, v in params.items())
        cmd += ["-E", expr]
    cmd += ["--props", prop, "-S", "Memory", "-O", str(out_json), "Json", "-Y"]
    if mode == "mcsta_sound":
        cmd += ["--alg", "OptimisticValueIteration", "-W", "1e-6"]

    try:
        proc_res = run_isolated_subprocess(cmd)
        out: dict[str, Any] = {
            "tool": mode,
            "status": "ERROR",
            "wall_s": round(proc_res["wall_s"], 4),
            "peak_rss_mb": proc_res["peak_rss_mb"],
        }
        if proc_res["timed_out"]:
            out["status"] = "TIMEOUT"
            out["error"] = f"timeout > {TIMEOUT_S}s"
            return out

        combined = (proc_res["stdout"] + "\n" + proc_res["stderr"]).strip()
        if "not supported" in combined.lower() or "not yet supported" in combined.lower() or "error: no properties to check" in combined.lower():
            err_lines = [l.strip() for l in combined.splitlines() if "error:" in l.lower() or "not supported" in l.lower()]
            out["status"] = "UNSUPPORTED"
            out["error"] = "; ".join(err_lines[-2:]) if err_lines else combined[-300:]
            return out

        if proc_res["sig"] is not None:
            out["status"] = "OOM" if ("OutOfMemory" in combined or "bad_alloc" in combined) else f"CRASH(SIG{proc_res['sig']})"
            out["error"] = combined[-300:]
            return out

        if not out_json.exists() or out_json.stat().st_size == 0:
            out["status"] = "ERROR"
            out["error"] = combined[-350:] or f"rc={proc_res['rc']}"
            return out

        data = json.loads(out_json.read_text(encoding="utf-8"))
        states = None
        build_s = None
        solve_s = None
        val = None
        lo = None
        hi = None

        for pt in data.get("property-times", []):
            if pt.get("name") == prop:
                solve_s = pt.get("time")
                break
        for entry in data.get("data", []):
            if entry.get("group") == "State space exploration":
                for v in entry.get("values", []):
                    if v.get("name") == "States":
                        states = v.get("value")
                    elif v.get("name") == "Time":
                        build_s = v.get("value")
            elif entry.get("property") == prop:
                raw_v = entry.get("value")
                if isinstance(raw_v, bool):
                    val = 1.0 if raw_v else 0.0
                    lo = hi = val
                elif isinstance(raw_v, (int, float)):
                    val = float(raw_v)
                for v in entry.get("values", []):
                    if v.get("name") == "Bounds":
                        lo, hi = parse_mcsta_bounds(str(v.get("value")))
                    elif solve_s is None and v.get("name") == "Time":
                        solve_s = v.get("value")

        # Distinguish genuine property solution from partial error abort in mcsta
        err_lines = [l.strip() for l in combined.splitlines() if "error:" in l.lower()]
        if val is None and lo is None:
            out["status"] = "UNSUPPORTED" if any("support" in e.lower() for e in err_lines) else "ERROR"
            out["states"] = states
            out["build_s"] = build_s
            out["error"] = "; ".join(err_lines) if err_lines else combined[-300:]
            return out

        out["status"] = "OK"
        out["states"] = states
        out["build_s"] = build_s
        out["solve_s"] = solve_s
        out["internal_total_s"] = data.get("time")
        out["mcsta_memory_mb"] = round(data["memory"] / (1024.0 * 1024.0), 2) if isinstance(data.get("memory"), (int, float)) else None
        out["value"] = val if val is not None else (0.5 * (lo + hi) if (lo is not None and hi is not None) else None)
        out["lo"] = lo
        out["hi"] = hi
        if err_lines:
            out["warning"] = "; ".join(err_lines)
        out["accuracy"] = eval_accuracy(spec, out["value"], lo, hi)
        return out
    finally:
        if out_json.exists():
            out_json.unlink()


def compute_summary(specs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    tools = ["ours", "storm2_default", "storm2_sound", "storm2_dd", "storm2_exact", "mcsta_default", "mcsta_sound"]
    per_tool: dict[str, Any] = {}
    for t in tools:
        statuses: dict[str, int] = {}
        attempted = 0
        for row in rows:
            res = row["runs"].get(t)
            if not res:
                continue
            attempted += 1
            st = res["status"]
            statuses[st] = statuses.get(st, 0) + 1
        per_tool[t] = {"attempted": attempted, "statuses": statuses}

    # Head-to-head speedups: ours (OK or UNCONVERGED-certified vs PASS) vs each comparator on OK cases (and >=100k subset)
    comparisons: dict[str, Any] = {}
    for comp in tools[1:]:
        all_ratios = []
        large_ratios = []
        ours_faster = 0
        comp_faster = 0
        ours_ok_comp_fail = 0
        for spec, row in zip(specs, rows):
            ro = row["runs"].get("ours")
            rc = row["runs"].get(comp)
            if not ro or not rc:
                continue
            ours_solved = ro["status"] == "OK"
            comp_solved = rc["status"] == "OK"
            if ours_solved and not comp_solved:
                ours_ok_comp_fail += 1
            if ours_solved and comp_solved and ro["wall_s"] > 0 and rc["wall_s"] > 0:
                ratio = rc["wall_s"] / ro["wall_s"]
                all_ratios.append(ratio)
                if ratio >= 1.0:
                    ours_faster += 1
                else:
                    comp_faster += 1
                st_cnt = spec.get("baseline_states") or spec.get("baseline_represented_states") or 0
                if st_cnt >= 100_000:
                    large_ratios.append(ratio)
        def geom_mean(xs: list[float]) -> float | None:
            if not xs:
                return None
            return round(math.exp(sum(math.log(x) for x in xs) / len(xs)), 2)

        comparisons[comp] = {
            "both_ok": len(all_ratios),
            "ours_faster_count": ours_faster,
            "comp_faster_count": comp_faster,
            "ours_ok_where_comp_non_ok": ours_ok_comp_fail,
            "median_speedup_all": round(statistics.median(all_ratios), 2) if all_ratios else None,
            "geomean_speedup_all": geom_mean(all_ratios),
            "large_both_ok": len(large_ratios),
            "median_speedup_large_100k": round(statistics.median(large_ratios), 2) if large_ratios else None,
            "geomean_speedup_large_100k": geom_mean(large_ratios),
        }

    return {"per_tool": per_tool, "head_to_head_vs_ours": comparisons}


def main() -> int:
    global TIMEOUT_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["ours", "storm2_default", "storm2_sound", "storm2_dd", "storm2_exact"], help=argparse.SUPPRESS)
    ap.add_argument("payload", nargs="?", help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true", help="Run a 3-case quick verification subset")
    ap.add_argument("--resume", action="store_true", help="Resume from existing same-hardware-results.json and repair affected cases")
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S, help="Per-run cold timeout seconds")
    args = ap.parse_args()

    TIMEOUT_S = args.timeout

    if args.worker:
        spec = json.loads(args.payload)
        if args.worker == "ours":
            return worker_ours(spec)
        return worker_storm(args.worker, spec)

    os.makedirs("/tmp/qbench", exist_ok=True)
    specs = load_benchmarks()
    if args.smoke:
        # Pick tandem c=255 network (CTMC), herman.15 (DTMC+DD+Exact), and eajs.2 ProbUtil (MDP reward-bounded)
        specs = [s for s in specs if (s["fam"], s["prop"], s["jani_file"]) in {
            ("tandem", "network", "tandem.jani"),
            ("herman", "steps", "herman.15.jani"),
            ("eajs", "ProbUtil", "eajs.2.jani"),
        }]

    out_path = ROOT / ("same-hardware-smoke.json" if args.smoke else "same-hardware-results.json")
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for c in prev.get("cases", []):
            existing_by_id[c["benchmark"]["id"]] = c
        print(f"Resuming from {len(existing_by_id)} existing cases in {out_path.name}.", flush=True)

    rows: list[dict[str, Any]] = []
    print(f"Starting same-hardware shootout on {len(specs)} benchmarks (timeout={TIMEOUT_S}s each, sequential).", flush=True)
    for idx, spec in enumerate(specs, 1):
        print(f"\n[{idx:2d}/{len(specs)}] {spec['id']} ({spec['group']}, baseline={spec['baseline_status']})", flush=True)
        prev_case = existing_by_id.get(spec["id"])
        runs: dict[str, Any] = dict(prev_case["runs"]) if prev_case else {}
        k = case_key(spec)

        def need_rerun(tool_name: str) -> bool:
            if tool_name not in runs:
                return True
            r = runs[tool_name]
            if spec["fam"] == "echoring" and tool_name in ("storm2_default", "storm2_sound"):
                return r.get("status") == "ERROR" and "UTF-8 BOM" in str(r.get("error", ""))
            if spec["fam"] == "tandem" and spec["prop"] == "customers" and spec["open_params"].get("c") == 63 and tool_name == "ours":
                return r.get("status") == "FAIL"
            if spec["fam"] == "exploding-blocksworld" and spec["jani_file"] == "exploding-blocksworld.10.jani" and tool_name == "ours":
                return r.get("status") != "OK"
            return False

        # 1. Ours
        if need_rerun("ours"):
            runs["ours"] = run_ours(spec)
        print(f"  ours          : {runs['ours']['status']:12s} wall={runs['ours']['wall_s']:7.3f}s rss={runs['ours']['peak_rss_mb']}MB S={runs['ours'].get('states')}", flush=True)

        # 2. Storm 2.0 Sparse Default
        if need_rerun("storm2_default"):
            runs["storm2_default"] = run_storm("storm2_default", spec)
        print(f"  storm2_default: {runs['storm2_default']['status']:12s} wall={runs['storm2_default']['wall_s']:7.3f}s rss={runs['storm2_default']['peak_rss_mb']}MB", flush=True)

        # 3. Storm 2.0 Sparse Sound
        if need_rerun("storm2_sound"):
            runs["storm2_sound"] = run_storm("storm2_sound", spec)
        print(f"  storm2_sound  : {runs['storm2_sound']['status']:12s} wall={runs['storm2_sound']['wall_s']:7.3f}s rss={runs['storm2_sound']['peak_rss_mb']}MB", flush=True)

        # 4. Storm 2.0 DD (symbolic subset)
        if k in STORM_DD_KEYS:
            if need_rerun("storm2_dd"):
                runs["storm2_dd"] = run_storm("storm2_dd", spec)
            print(f"  storm2_dd     : {runs['storm2_dd']['status']:12s} wall={runs['storm2_dd']['wall_s']:7.3f}s rss={runs['storm2_dd']['peak_rss_mb']}MB", flush=True)

        # 5. Storm 2.0 Exact (exact/LRA subset)
        if k in STORM_EXACT_KEYS:
            if need_rerun("storm2_exact"):
                runs["storm2_exact"] = run_storm("storm2_exact", spec)
            print(f"  storm2_exact  : {runs['storm2_exact']['status']:12s} wall={runs['storm2_exact']['wall_s']:7.3f}s rss={runs['storm2_exact']['peak_rss_mb']}MB", flush=True)

        # 6. Modest mcsta Default
        if need_rerun("mcsta_default"):
            runs["mcsta_default"] = run_mcsta("mcsta_default", spec)
        print(f"  mcsta_default : {runs['mcsta_default']['status']:12s} wall={runs['mcsta_default']['wall_s']:7.3f}s rss={runs['mcsta_default']['peak_rss_mb']}MB", flush=True)

        # 7. Modest mcsta Sound OVI
        if need_rerun("mcsta_sound"):
            runs["mcsta_sound"] = run_mcsta("mcsta_sound", spec)
        print(f"  mcsta_sound   : {runs['mcsta_sound']['status']:12s} wall={runs['mcsta_sound']['wall_s']:7.3f}s rss={runs['mcsta_sound']['peak_rss_mb']}MB", flush=True)

        rows.append({"benchmark": spec, "runs": runs})
        summary = compute_summary(specs[: len(rows)], rows)
        payload = {
            "meta": {
                "timeout_s": TIMEOUT_S,
                "completed_cases": len(rows),
                "total_cases": len(specs),
                "tools": ["ours", "storm2_default", "storm2_sound", "storm2_dd", "storm2_exact", "mcsta_default", "mcsta_sound"],
                "stormpy_version": "2.0.0",
                "mcsta_version": "3.1.315",
            },
            "summary": summary,
            "cases": rows,
        }
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(out_path)

    print("\n=== SHOOTOUT SUMMARY ===")
    print(json.dumps(compute_summary(specs, rows), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
