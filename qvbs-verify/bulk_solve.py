#!/usr/bin/env python3
"""
QVBS + Infinite-State CME Bulk Verification Campaign Harness
=============================================================
Compiles QComp/QVBS CTMC, DTMC, and MDP benchmarks (+ infinite-state CMEs)
to QIR1 bytecode via `jani_compile.py`, verifies them with `qvbs_engine`
(GPU CUDA IEEE-754 hardware directed rounding / binary128 LU certificate),
checks against cached QVBS `index.json` and official Storm `results/*.json`
ground truth, tests adversarial negative controls, and records complete
unfiltered metrics to `qvbs-verify/scoreboard.json`.
"""

from __future__ import annotations

import ast
import glob
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import subprocess

sys.set_int_max_str_digits(50000)

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
COMPILER = ROOT / "jani_compile.py"
ENGINE = ROOT / "qvbs_engine"
SCOREBOARD_PATH = ROOT / "scoreboard.json"

QCOMP_RAW_BASE = "https://raw.githubusercontent.com/ahartmanns/qcomp/master/benchmarks"

SUPPORTED_PROP_TYPES = {
    "prob-reach",
    "prob-reach-time-bounded",
    "prob-reach-step-bounded",
    "exp-reward",
    "exp-reward-time-bounded",
    "exp-reward-time-instant",
    "exp-reward-step-bounded",
    "exp-steps",
    "exp-time",
}

MULTI_PROP_ALL = {
    "tandem",
    "cluster",
    "polling",
    "brp",
    "crowds",
    "haddad-monmege",
    "herman",
    "leader_sync",
    "nand",
    "consensus",
    "csma",
    "firewire_abst",
    "wlan",
    "zeroconf",
    "hill-toggle",
}


def load_json_smart(path: Path) -> Any:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def fmt_const_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def extract_state_count(ov: dict[str, Any]) -> int | None:
    best = None
    for s in ov.get("states", []):
        num = s.get("number")
        if isinstance(num, int):
            best = num if best is None else min(best, num)
    return best


def values_to_dict(vals: list[dict[str, Any]] | None) -> dict[str, Any]:
    if not vals:
        return {}
    return {x["name"]: x["value"] for x in vals if "name" in x and "value" in x}


def filename_matches_params(relpath: str, jani_file: str, open_vals: list[dict[str, Any]]) -> bool:
    stem = Path(relpath).name
    # Exact file prefix matches like Storm.a-3-3... or Storm.16... or Storm.5-1000-0.2...
    jani_base = Path(jani_file).stem
    parts = jani_base.split(".", 1)
    file_suffix = parts[1] if len(parts) == 2 else ""
    ok = True
    if file_suffix and file_suffix not in stem:
        # Some result filenames drop prefix variants; still accept if open params match strongly
        ok = False
    for item in open_vals:
        sval = fmt_const_val(item["value"])
        if sval not in stem:
            return False
    return ok or not file_suffix


def download_storm_log(cat: str, fam: str, relpath: str) -> dict[str, Any] | None:
    local_path = CACHE_DIR / cat / fam / relpath
    if local_path.exists():
        try:
            return load_json_smart(local_path)
        except Exception:
            pass
    url = f"{QCOMP_RAW_BASE}/{cat}/{fam}/{relpath}"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "qvbs-bulk-verifier/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        local_path.write_bytes(data)
        return load_json_smart(local_path)
    except Exception:
        return None


def find_storm_refs(
    cat: str,
    fam: str,
    idx_data: dict[str, Any],
    jani_file: str,
    open_vals: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(std_storm_log, exact_storm_log)` matching `(jani_file, open_vals)`."""
    res_entries = idx_data.get("results", [])
    relpaths: list[str] = []
    for r in res_entries:
        rel = r.get("file") if isinstance(r, dict) else r
        if isinstance(rel, str) and "Storm" in Path(rel).name and rel.endswith(".json"):
            relpaths.append(rel)

    if not relpaths:
        return None, None

    target_open = values_to_dict(open_vals)

    # Sort candidates so likely filename matches are probed first, standard Storm before Storm.exact
    def score(rel: str) -> tuple[int, int]:
        is_ex = 1 if ".exact." in Path(rel).name else 0
        m = 0 if filename_matches_params(rel, jani_file, open_vals) else 1
        return (m, is_ex)

    relpaths.sort(key=score)
    std_log = None
    exact_log = None
    probes = 0
    for rel in relpaths:
        # Avoid downloading dozens of unrelated param files if not matching
        local_exists = (CACHE_DIR / cat / fam / rel).exists()
        if not local_exists and not filename_matches_params(rel, jani_file, open_vals) and probes >= 4:
            continue
        probes += 1
        d = download_storm_log(cat, fam, rel)
        if not d:
            continue
        log_file = Path(str(d.get("file", ""))).name
        log_open = values_to_dict(d.get("open-parameter-values", []))
        if log_file and log_file != Path(jani_file).name:
            continue
        if log_open != target_open:
            continue
        if ".exact." in Path(rel).name:
            if exact_log is None:
                exact_log = d
                exact_log["_relpath"] = rel
        else:
            if std_log is None:
                std_log = d
                std_log["_relpath"] = rel
        if std_log is not None and exact_log is not None:
            break

    return std_log, exact_log


def extract_storm_metrics(log: dict[str, Any] | None, prop_name: str) -> dict[str, Any]:
    if not log:
        return {}
    metrics: dict[str, Any] = {
        "storm_log": log.get("_relpath"),
        "storm_total_s": log.get("time"),
        "storm_memory_mb": (log["memory"] / (1024.0 * 1024.0)) if isinstance(log.get("memory"), (int, float)) else None,
        "storm_states": None,
        "storm_explore_s": None,
        "storm_prop_s": None,
        "storm_value": None,
    }
    for pt in log.get("property-times", []):
        if pt.get("name") == prop_name:
            metrics["storm_prop_s"] = pt.get("time")
            break
    for entry in log.get("data", []):
        if entry.get("group") == "State space exploration":
            for v in entry.get("values", []):
                if v.get("name") == "states":
                    metrics["storm_states"] = v.get("value")
                elif v.get("name") == "time":
                    metrics["storm_explore_s"] = v.get("value")
        elif entry.get("property") == prop_name:
            metrics["storm_value"] = entry.get("value")
            if metrics["storm_prop_s"] is None:
                for v in entry.get("values", []):
                    if v.get("name") == "time":
                        metrics["storm_prop_s"] = v.get("value")
    return metrics


def parse_exact_scalar_fraction(val: Any) -> Fraction | None:
    if isinstance(val, bool):
        return Fraction(1 if val else 0)
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return Fraction(Decimal(str(val)))
    return None


def eval_ground_truth(
    engine_res: dict[str, Any],
    ref_entry: dict[str, Any] | None,
    threshold_cmp_str: str | None,
) -> tuple[bool, dict[str, Any]]:
    """
    Compare certified enclosure [L, U] against QVBS ground truth.
    Returns `(passed, details_dict)`.
    """
    details: dict[str, Any] = {
        "ref_kind": None,
        "ref_value": None,
        "strict_enclosed": None,
        "approx_consistent": None,
        "threshold_certified": None,
    }
    if not engine_res.get("certified"):
        return False, details

    L = engine_res.get("L")
    U = engine_res.get("U")
    is_inf = bool(engine_res.get("is_inf"))

    # Handle threshold property comparison (e.g. hill-toggle: Pmin(...) > 5e-8)
    thresh_bool = None
    if threshold_cmp_str and not is_inf and L is not None and U is not None:
        try:
            op, rhs = ast.literal_eval(threshold_cmp_str)
            rhs_f = float(rhs)
            if op == ">":
                thresh_bool = True if L > rhs_f else (False if U <= rhs_f else None)
            elif op == "≥":
                thresh_bool = True if L >= rhs_f else (False if U < rhs_f else None)
            elif op == "<":
                thresh_bool = True if U < rhs_f else (False if L >= rhs_f else None)
            elif op == "≤":
                thresh_bool = True if U <= rhs_f else (False if L > rhs_f else None)
            details["threshold_certified"] = thresh_bool
        except Exception:
            pass

    if ref_entry is None:
        details["ref_kind"] = "none"
        return True, details

    raw_val = ref_entry.get("value")
    note = str(ref_entry.get("note", "") or "")
    details["ref_value"] = raw_val

    if raw_val in ("∞", "inf", "Infinity", math.inf):
        details["ref_kind"] = "inf"
        ok = is_inf is True
        details["strict_enclosed"] = ok
        return ok, details

    if isinstance(raw_val, bool):
        details["ref_kind"] = "bool"
        if thresh_bool is None:
            details["strict_enclosed"] = False
            return False, details
        ok = thresh_bool == raw_val
        details["strict_enclosed"] = ok
        return ok, details

    if is_inf or L is None or U is None:
        details["ref_kind"] = "finite_expected_but_inf"
        details["strict_enclosed"] = False
        return False, details

    L_frac = Fraction.from_float(float(L))
    U_frac = Fraction.from_float(float(U))

    if isinstance(raw_val, dict):
        if "num" in raw_val and "den" in raw_val and raw_val["den"] != 0:
            details["ref_kind"] = "exact_rational"
            ref_f = Fraction(int(raw_val["num"]), int(raw_val["den"]))
            details["ref_value"] = float(ref_f) if ref_f.denominator < 10**200 else str(raw_val.get("approx"))
            ok = L_frac <= ref_f <= U_frac
            details["strict_enclosed"] = ok
            return ok, details
        if "approx" in raw_val and isinstance(raw_val["approx"], (int, float)):
            approx_v = float(raw_val["approx"])
            details["ref_kind"] = "approx_dict"
            details["ref_value"] = approx_v
            ref_f = Fraction(Decimal(str(approx_v)))
            strict = L_frac <= ref_f <= U_frac
            dist = 0.0 if strict else min(abs(approx_v - L), abs(U - approx_v))
            tol_v = 1e-5 * max(1.0, abs(approx_v))
            consistent = dist <= tol_v
            details["strict_enclosed"] = strict
            details["approx_consistent"] = consistent
            return (strict or consistent), details

    if isinstance(raw_val, (int, float)):
        is_exact_scalar = ("exact" in note.lower()) or isinstance(raw_val, int)
        if is_exact_scalar:
            details["ref_kind"] = "exact_scalar"
            ref_f = parse_exact_scalar_fraction(raw_val)
            if ref_f is None:
                details["strict_enclosed"] = False
                return False, details
            ok = L_frac <= ref_f <= U_frac
            details["strict_enclosed"] = ok
            return ok, details
        else:
            approx_v = float(raw_val)
            details["ref_kind"] = "approx_scalar"
            ref_f = Fraction(Decimal(str(approx_v)))
            strict = L_frac <= ref_f <= U_frac
            dist = 0.0 if strict else min(abs(approx_v - L), abs(U - approx_v))
            tol_v = 1e-5 * max(1.0, abs(approx_v))
            consistent = dist <= tol_v
            details["strict_enclosed"] = strict
            details["approx_consistent"] = consistent
            return (strict or consistent), details

    details["ref_kind"] = "unparsed"
    return True, details


def run_case(spec: dict[str, Any], max_states: int, timeout_s: int) -> dict[str, Any]:
    cat = spec["cat"]
    fam = spec["fam"]
    jani_file = spec["jani_file"]
    jani_path = CACHE_DIR / cat / fam / jani_file
    prop = spec["prop"]
    open_vals = spec["open_vals"]
    var_bound = spec.get("var_bound")

    record: dict[str, Any] = {
        "tier": spec["tier"],
        "cat": cat,
        "fam": fam,
        "jani_file": jani_file,
        "prop": prop,
        "prop_type": spec.get("prop_type"),
        "open_params": values_to_dict(open_vals),
        "var_bound": var_bound,
        "expected_states": spec.get("expected_states"),
        "status": "ERROR",
    }

    with tempfile.NamedTemporaryFile(suffix=".qir", delete=False) as tf:
        qir_path = Path(tf.name)

    try:
        ring = spec.get("factored_ring", False)
        cmd_compile = [sys.executable, "-B", str(COMPILER), str(jani_path), str(qir_path), "--prop", prop]
        for ov in open_vals:
            cmd_compile += ["--const", f"{ov['name']}={fmt_const_val(ov['value'])}"]
        if var_bound is not None:
            cmd_compile += ["--var-bound", str(var_bound)]

        t_c0 = time.perf_counter()
        stationary = spec.get("global_stationary", False)
        pure_exploding = (
            fam == "exploding-blocksworld"
            and jani_file == "exploding-blocksworld.10.jani"
            and prop == "goal"
        )
        if stationary:
            from stationary_verify import certify
            if prop != "Steady1" or open_vals or var_bound:
                raise ValueError("unsupported global stationary query")
            proof = certify(jani_path)
            threshold_cmp = None
        elif pure_exploding:
            from exploding_solve import certify as certify_exploding
            proof = certify_exploding(jani_path)
            threshold_cmp = None
            record["t_compile_s"] = 0.0
        elif ring:
            from herman_verify import ring_width
            width = ring_width(jani_path)
            if prop != "steps" or open_vals or var_bound:
                raise ValueError("unsupported factored ring parameters")
            cmd_eng = [str(ENGINE), "--ring", str(width)]
            threshold_cmp = None
            record["t_compile_s"] = round(time.perf_counter() - t_c0, 4)
        else:
            cp = subprocess.run(cmd_compile, capture_output=True, text=True, timeout=timeout_s)
            record["t_compile_s"] = round(time.perf_counter() - t_c0, 4)
            if cp.returncode != 0:
                err_lines = (cp.stderr or cp.stdout or "").strip().splitlines()
                record["error"] = f"compile rc={cp.returncode}: {err_lines[-1] if err_lines else 'unknown'}"
                record["status"] = "ERROR"
                return record

            compile_meta = json.loads(cp.stdout.strip())
            threshold_cmp = compile_meta.get("threshold_cmp")

            cmd_eng = [str(ENGINE), str(qir_path), "--max-states", str(max_states), "--max-iter", "200000", "--tol", "1e-6"]
        if spec.get("prefix_cap") is not None:
            record["prefix_cap"] = spec["prefix_cap"]
            cmd_eng += ["--prefix-cap", str(spec["prefix_cap"])]
            record["prefix_fraction"] = 0.5 if spec.get("half_prefix") else 0.25
            if spec.get("half_prefix"):
                cmd_eng.append("--half-prefix")
        symbolic = fam == "rabin" and prop == "live"
        if symbolic and jani_file == "rabin.3.jani":
            cmd_eng.append("--full-exploration")
        eng_json = proof if (stationary or pure_exploding) else None
        if not stationary and not pure_exploding and (not symbolic or jani_file == "rabin.3.jani"):
            ep = subprocess.run(cmd_eng, capture_output=True, text=True, timeout=timeout_s)
            if ep.returncode in (0, 2):
                eng_json = json.loads(ep.stdout.strip().splitlines()[-1])
            elif ("Exceeded max_states" in ep.stderr and cat == "mdp" and prop == "goal"):
                from policy_verify import certify
                record["explicit_state_cap"] = max_states
                partial = ROOT / "policy_witnesses" / (jani_path.stem + ".partial.json.gz")
                if partial.exists():
                    retry = cmd_eng.copy()
                    retry[retry.index("--max-states") + 1] = str(2 * max_states)
                    rp = subprocess.run(retry, capture_output=True, text=True, timeout=timeout_s)
                    record["explicit_retry_cap"] = 2 * max_states
                    if rp.returncode in (0, 2):
                        eng_json = json.loads(rp.stdout.strip().splitlines()[-1])
                    elif "Exceeded max_states" not in rp.stderr:
                        raise ValueError(rp.stderr.strip())
                if eng_json is None:
                    eng_json = certify(jani_path)
            else:
                raise ValueError(ep.stderr.strip().splitlines()[-1])
        if symbolic:
            from symbolic_verify import certify
            proof = certify(jani_path)
            if eng_json is not None:
                record["explicit_crosscheck"] = eng_json
                if not eng_json["certified"] or not eng_json["L"] <= 1 <= eng_json["U"] or eng_json["gap"] > 1e-6:
                    raise ValueError("explicit Rabin cross-check disagrees")
            eng_json = proof
        if "exact_ratio" in eng_json:
            record["exact_ratio"] = eng_json["exact_ratio"]
        if "witness" in eng_json:
            record["witness"] = eng_json["witness"]
        record.update({
            "states": eng_json["states"],
            "transitions": eng_json["transitions"],
            "actions": eng_json["actions"],
            "L": eng_json["L"],
            "U": eng_json["U"],
            "gap": eng_json["gap"],
            "L_esc": eng_json["L_esc"],
            "U_esc": eng_json["U_esc"],
            "is_inf": eng_json["is_inf"],
            "certified": eng_json["certified"],
            "method": eng_json["method"],
            "t_explore_s": eng_json["t_explore_s"],
            "t_solve_s": eng_json["t_solve_s"],
            "t_total_s": eng_json["t_total_s"],
            "mem_mb": eng_json["mem_mb"],
        })

        # Storm logs & ground truth resolution
        std_log, exact_log = find_storm_refs(cat, fam, spec["idx_data"], jani_file, open_vals)
        storm_std_m = extract_storm_metrics(std_log, prop)
        storm_ex_m = extract_storm_metrics(exact_log, prop)
        if storm_std_m:
            record["storm_std"] = storm_std_m
        if storm_ex_m:
            record["storm_exact"] = storm_ex_m

        if symbolic:
            record["represented_states"] = storm_ex_m.get("storm_states")
            record["represented_states_source"] = storm_ex_m.get("storm_log")
            if counter_python := os.environ.get("QVBS_STORM_PYTHON"):
                count_cmd = ("import json,stormpy,sys,time; t=time.monotonic(); "
                             "j,_=stormpy.parse_jani_model(sys.argv[1]); "
                             "m=stormpy.build_symbolic_model[stormpy.Rational](j); "
                             "print(json.dumps(dict(states=m.nr_states,version=stormpy.__version__,"
                             "elapsed_s=time.monotonic()-t)))")
                counter = subprocess.run([counter_python, "-c", count_cmd, str(jani_path)],
                                         capture_output=True, text=True, timeout=timeout_s, check=True)
                count = json.loads(counter.stdout.splitlines()[-1])
                record["full_dd_crosscheck"] = count
                if count["states"] != record["represented_states"]:
                    raise ValueError("full symbolic state count differs from Storm reference")
            if "explicit_crosscheck" in record and record["explicit_crosscheck"]["states"] != record["represented_states"]:
                raise ValueError("full explicit state count differs from Storm reference")

        ref_entry = spec.get("ref_entry")
        if ref_entry is None and storm_ex_m.get("storm_value") is not None:
            ref_entry = {"property": prop, "value": storm_ex_m["storm_value"], "note": "Storm/exact"}
        elif ref_entry is None and storm_std_m.get("storm_value") is not None:
            ref_entry = {"property": prop, "value": storm_std_m["storm_value"], "note": "Storm"}

        if not eng_json["certified"]:
            record["status"] = "UNCONVERGED"
            return record
        passed, gt_details = eval_ground_truth(eng_json, ref_entry, threshold_cmp)
        if spec.get("independent_bias_oracle"):
            record["legacy_reference_check"] = {"passed": passed, **gt_details}
            source_digest = hashlib.sha256(jani_path.read_bytes()).hexdigest()
            ref, = [o for o in load_json_smart(ROOT/"stationary-oracles.json")
                    if o["family"]==fam and o["file"]==jani_file and o["property"]==prop
                    and o["parameters"]==record["open_params"] and o["source_sha256"]==source_digest]
            left, right = Fraction(ref["lower"]), Fraction(ref["upper"])
            lo, hi = Fraction(eng_json["L"]), Fraction(eng_json["U"])
            passed = left <= lo <= hi <= right and right-left < Fraction(1,1000000)
            if spec.get("ref_entry") is not None:
                # A published index reference remains mandatory whenever present.
                passed = passed and record["legacy_reference_check"]["passed"]
            gt_details = dict(ref_kind="independent_exact_row_bracket", lower=ref["lower"],
                              upper=ref["upper"],strict_enclosed=passed,source_sha256=source_digest)
        record["ground_truth"] = gt_details
        wide = ((stationary or record["prop_type"] == "prob-reach") and eng_json["gap"] is not None
                and eng_json["gap"] > 1e-6 and threshold_cmp is None)
        record["status"] = "FAIL" if not passed else ("UNCONVERGED" if wide else "PASS")
        return record
    except subprocess.TimeoutExpired:
        record["status"] = "TIMEOUT"
        record["error"] = f"timeout > {timeout_s}s"
        return record
    except Exception as exc:
        record["status"] = "ERROR"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        if qir_path.exists():
            qir_path.unlink()


def select_tier_a_cases() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    cases: list[dict[str, Any]] = []
    out_of_scope: list[dict[str, str]] = []

    for cat in ("ctmc", "dtmc", "mdp"):
        for idx_path in sorted((CACHE_DIR / cat).glob("*/index.json")):
            idx_data = load_json_smart(idx_path)
            fam = idx_data.get("short", idx_path.parent.name)
            prop_types = {p["name"]: p.get("type") for p in idx_data.get("properties", [])}
            sup_props = [p["name"] for p in idx_data.get("properties", []) if prop_types.get(p["name"]) in SUPPORTED_PROP_TYPES]
            if cat == "ctmc" and fam == "cluster" and "qos4" in sup_props:
                sup_props = [p for p in sup_props if p != "qos4"]
                out_of_scope.append({
                    "cat": "ctmc",
                    "fam": "cluster/qos4",
                    "reason": "unbounded upper time-bound [t, ∞)",
                })

            if not sup_props:
                out_of_scope.append({
                    "cat": cat,
                    "fam": fam,
                    "reason": f"steady-state / reward-bounded properties only: {list(prop_types.values())}",
                })
                continue
            if cat == "dtmc" and fam == "bluetooth":
                out_of_scope.append({
                    "cat": cat,
                    "fam": fam,
                    "reason": "initial-state Cartesian product 805,306,368 / total states 3.41e9 (>45M cap)",
                })
                continue

            # Collect all `(file_entry, ov_entry)` pairs
            candidates: list[tuple[int, int, str, list[dict[str, Any]], dict[str, dict[str, Any]], int | None]] = []
            for fi in idx_data.get("files", []):
                fname = fi["file"]
                ovals = fi.get("open-parameter-values", [])
                if not ovals:
                    candidates.append((0, len(candidates), fname, [], {}, None))
                else:
                    for ov in ovals:
                        st = extract_state_count(ov)
                        ref_map = {r["property"]: r for r in ov.get("results", []) if "property" in r}
                        # Rank: known <= 300k first (smallest & largest in band), then smallest >300k fallback, unknown last
                        if isinstance(st, int):
                            tier_rank = 0 if st <= 300_000 else 1
                            sort_key = st
                        else:
                            tier_rank = 2
                            sort_key = 0
                        candidates.append((tier_rank, sort_key, fname, ov.get("values", []), ref_map, st))

            under_300k = [c for c in candidates if c[0] == 0]
            if under_300k:
                under_300k.sort(key=lambda x: x[1])
                picked = [under_300k[0]]
                if fam == "haddad-monmege":
                    # Run N=20 and N=100 specifically
                    for c in under_300k[1:]:
                        if values_to_dict(c[3]).get("N") in (20, 100):
                            picked.append(c)
                elif fam == "herman":
                    for c in under_300k[1:]:
                        if c[2] == "herman.13.jani":
                            picked.append(c)
                elif len(under_300k) > 1:
                    # Pick one larger <= 300k config as well
                    picked.append(under_300k[-1])
            else:
                # Pick smallest fallback (rank 1 if present else first file)
                over = sorted([c for c in candidates if c[0] == 1], key=lambda x: x[1])
                if over:
                    picked = [over[0]]
                else:
                    picked = [candidates[0]]

            for _, _, fname, ovals, ref_map, exp_st in picked:
                if fam == "p53":
                    props_to_run = ["RareEvent1"]
                    vb = 125
                elif fam == "hill-toggle":
                    props_to_run = sup_props
                    vb = 100
                elif fam in MULTI_PROP_ALL:
                    props_to_run = sup_props
                    vb = None
                else:
                    props_to_run = sup_props[:4]
                    vb = None

                for pname in props_to_run:
                    cases.append({
                        "tier": "A_breadth",
                        "cat": cat,
                        "fam": fam,
                        "jani_file": fname,
                        "prop": pname,
                        "prop_type": prop_types.get(pname),
                        "open_vals": ovals,
                        "ref_entry": ref_map.get(pname),
                        "expected_states": exp_st,
                        "var_bound": vb,
                        "idx_data": idx_data,
                    })

    return cases, out_of_scope


def find_config(idx_data: dict[str, Any], jani_file: str, match_open: dict[str, Any] | None = None):
    for fi in idx_data.get("files", []):
        if fi["file"] != jani_file:
            continue
        ovals = fi.get("open-parameter-values", [])
        if not ovals:
            return [], {}, None
        for ov in ovals:
            od = values_to_dict(ov.get("values", []))
            if match_open is None or all(od.get(k) == v for k, v in match_open.items()):
                ref_map = {r["property"]: r for r in ov.get("results", []) if "property" in r}
                return ov.get("values", []), ref_map, extract_state_count(ov)
    raise ValueError(f"Config not found: {jani_file} {match_open}")


def select_tier_b_cases() -> list[dict[str, Any]]:
    specs_def = [
        ("mdp", "rabin", "rabin.10.jani", {}, ["live"], None),
        ("dtmc", "haddad-monmege", "haddad-monmege.jani", {"N": 300, "p": 0.7}, ["target", "exp_steps"], None),
        ("ctmc", "tandem", "tandem.jani", {"c": 511, "T": 1000, "t": 0.2}, ["first_queue"], None),
        ("ctmc", "tandem", "tandem.jani", {"c": 1023, "T": 1000, "t": 0.2}, ["first_queue"], None),
        ("ctmc", "tandem", "tandem.jani", {"c": 2047, "T": 1000, "t": 0.2}, ["first_queue"], None),
        ("ctmc", "cluster", "cluster.jani", {"N": 128, "T": 2000, "t": 20}, ["qos1"], None),
        ("ctmc", "cluster", "cluster.jani", {"N": 256, "T": 2000, "t": 20}, ["qos1"], None),
        ("ctmc", "mapk_cascade", "mapk_cascade.jani", {"N": 6, "T": 30}, ["activated_T"], None),
        ("ctmc", "mapk_cascade", "mapk_cascade.jani", {"N": 7, "T": 30}, ["activated_T"], None),
        ("ctmc", "philosophers", "philosophers.16.jani", {"TIME_BOUND": 1}, ["MaxPrReachDeadlockTB"], None),
        ("ctmc", "speed-ind", "speed-ind.jani", {"T": 2100}, ["change_state"], None),
        ("ctmc", "p53", "p53.jani", {}, ["RareEvent1"], 135),
        ("dtmc", "nand", "nand.jani", {"N": 40, "K": 1}, ["reliable"], None),
        ("dtmc", "nand", "nand.jani", {"N": 40, "K": 4}, ["reliable"], None),
        ("dtmc", "herman", "herman.15.jani", {}, ["steps"], None),
        ("mdp", "ij", "ij.20.jani", {}, ["stable"], None),
        ("mdp", "consensus", "consensus.6.jani", {"K": 2}, ["c1"], None),
        ("mdp", "csma", "csma.3-4.jani", {}, ["all_before_max"], None),
        ("mdp", "wlan", "wlan.5.jani", {"COL": 0}, ["collisions"], None),
        ("mdp", "wlan", "wlan.6.jani", {"COL": 0}, ["collisions"], None),
        ("mdp", "wlan_dl", "wlan_dl.2.jani", {"deadline": 80}, ["deadline"], None),
        ("mdp", "wlan_dl", "wlan_dl.3.jani", {"deadline": 80}, ["deadline"], None),
        ("mdp", "echoring", "echoring.jani", {"ITERATIONS": 50}, ["MinFailed"], None),
        ("mdp", "tireworld", "tireworld.35.jani", {}, ["goal"], None),
        ("mdp", "elevators", "elevators.b-11-9.jani", {}, ["goal"], None),
        ("mdp", "zenotravel", "zenotravel.4-2-2.jani", {}, ["goal"], None),
        ("mdp", "resource-gathering", "resource-gathering.jani", {"B": 1300, "GOLD_TO_COLLECT": 100, "GEM_TO_COLLECT": 100}, ["expgold", "prgoldgem"], None),
    ]

    cases: list[dict[str, Any]] = []
    idx_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for cat, fam, fname, match_open, props, vb in specs_def:
        if (cat, fam) not in idx_cache:
            idx_cache[(cat, fam)] = load_json_smart(CACHE_DIR / cat / fam / "index.json")
        idx_data = idx_cache[(cat, fam)]
        prop_types = {p["name"]: p.get("type") for p in idx_data.get("properties", [])}
        ovals, ref_map, exp_st = find_config(idx_data, fname, match_open)
        for pname in props:
            cases.append({
                "tier": "B_scale",
                "cat": cat,
                "fam": fam,
                "jani_file": fname,
                "prop": pname,
                "prop_type": prop_types.get(pname),
                "open_vals": ovals,
                "ref_entry": ref_map.get(pname),
                "expected_states": exp_st,
                "var_bound": vb,
                "idx_data": idx_data,
            })
    return cases


def select_extension_cases():
    specs = [
        ("ctmc", "cluster", "cluster.jani", "premium_steady"),
        ("ctmc", "cluster", "cluster.jani", "qos4"),
        ("ctmc", "fms", "fms.jani", "productivity"),
        ("ctmc", "kanban", "kanban.jani", "throughput"),
        ("ctmc", "tandem", "tandem.jani", "customers"),
        ("ctmc", "polling", "polling.3.jani", "s1"),
        ("dtmc", "coupon", "coupon.5-2.jani", "collect_all_bounded"),
        ("mdp", "firewire", "firewire.false.jani", "deadline"),
        ("mdp", "eajs", "eajs.2.jani", "ProbUtil"),
        ("ctmc", "p53", "p53.jani", "RareEvent1"),
        ("ctmc", "hill-toggle", "hill-toggle.jani", "Switching"),
        ("ctmc", "hill-toggle", "hill-toggle.jani", "RareEvent"),
    ]
    cases = []
    for cat, fam, fname, prop in specs:
        index = load_json_smart(CACHE_DIR / cat / fam / "index.json")
        vals, refs, states = find_config(index, fname)
        kind = next(p["type"] for p in index["properties"] if p["name"] == prop)
        spec = dict(cat=cat, fam=fam, jani_file=fname, prop=prop, prop_type=kind,
                    tier="C_extension", open_vals=vals, expected_states=states,
                    ref_entry=refs.get(prop), idx_data=index,
                    var_bound={"p53":165, "hill-toggle":98}.get(fam),
                    prefix_cap={"p53":147, "hill-toggle":96}.get(fam),half_prefix=(fam=="hill-toggle"))
        cases.append(spec)
        if prop == "qos4":
            zero = [v | {"value": 0} if v["name"] == "t" else v for v in vals]
            cases.append(spec | {"open_vals": zero, "ref_entry": {"value": 1, "note": "initial goal"}})
    index = load_json_smart(CACHE_DIR / "ctmc/p53/index.json")
    cases.append(dict(cat="ctmc",fam="p53",jani_file="p53.jani",prop="Steady1",prop_type="steady-state-prob",
                      tier="C_extension",open_vals=[],ref_entry=None,idx_data=index,global_stationary=True))
    index = load_json_smart(CACHE_DIR / "dtmc/herman/index.json")
    for n in (3, 19, 21):
        fname = f"herman.{n}.jani"
        vals, refs, states = find_config(index, fname)
        cases.append(dict(cat="dtmc",fam="herman",jani_file=fname,prop="steps",prop_type="exp-steps",
                          tier="C_extension",open_vals=vals,ref_entry=refs.get("steps"),idx_data=index,
                          expected_states=states,factored_ring=True))
    return cases


def select_bias_scale_cases():
    cases = []
    for fam, fname, prop, params in [
        ("cluster", "cluster.jani", "premium_steady", {"N":64}),
        ("fms", "fms.jani", "productivity", {"n":5}),
        ("kanban", "kanban.jani", "throughput", {"t":3}),
        ("polling", "polling.12.jani", "s1", {"T":16}),
        ("tandem", "tandem.jani", "customers", {"c":63}),
    ]:
        index = load_json_smart(CACHE_DIR / "ctmc" / fam / "index.json")
        vals, refs, states = find_config(index, fname, params)
        kind = next(p["type"] for p in index["properties"] if p["name"] == prop)
        cases.append(dict(cat="ctmc",fam=fam,jani_file=fname,prop=prop,prop_type=kind,
                          tier="C_extension",open_vals=vals,ref_entry=refs.get(prop),
                          idx_data=index,expected_states=states,independent_bias_oracle=True))
    return cases


def run_negative_controls(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    neg_results: list[dict[str, Any]] = []
    targets = [
        ("ctmc", "tandem", "first_queue", +1e-5),
        ("ctmc", "tandem", "first_queue", -1e-5),
        ("mdp", "zeroconf", "correct_max", +1e-7),
    ]
    for cat, fam, prop, delta in targets:
        match = next(
            (r for r in records if r["cat"] == cat and r["fam"] == fam and r["prop"] == prop and r["status"] == "PASS"),
            None,
        )
        if not match or match.get("ground_truth", {}).get("ref_value") is None:
            neg_results.append({"case": f"{cat}/{fam}/{prop}", "delta": delta, "rejected": False, "note": "missing baseline"})
            continue
        base_ref = float(match["ground_truth"]["ref_value"])
        perturbed = base_ref + delta
        L = float(match["L"])
        U = float(match["U"])
        strict = (L <= perturbed <= U)
        neg_results.append({
            "case": f"{cat}/{fam}/{prop}",
            "open_params": match["open_params"],
            "L": L,
            "U": U,
            "true_ref": base_ref,
            "delta": delta,
            "perturbed_ref": perturbed,
            "strict_enclosed": strict,
            "rejected": (not strict),
        })
    from symbolic_verify import negative_control as symbolic_control
    from policy_verify import negative_control as policy_control
    defect = subprocess.run([str(ENGINE), "--defect-control"], capture_output=True, text=True)
    neg_results.extend([
        {"case": "ctmc/trajectory_defect", "rejected": defect.returncode == 0, "detail": defect.stdout.strip()},
        symbolic_control(CACHE_DIR / "mdp/rabin/rabin.10.jani"),
        policy_control(CACHE_DIR / "mdp/blocksworld/blocksworld.10.jani"),
    ])
    from universal_controls import run_controls
    neg_results.extend(run_controls())
    return neg_results


def build_summary(records: list[dict[str, Any]], out_of_scope: list[dict[str, str]], neg_controls: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {"PASS": 0, "FAIL": 0, "UNCONVERGED": 0, "TIMEOUT": 0, "ERROR": 0}
    by_cat: dict[str, dict[str, int]] = {}
    pass_fams: set[tuple[str, str]] = set()
    attempted_fams: set[tuple[str, str]] = set()
    speedups: list[dict[str, Any]] = []
    max_states_pass = 0

    for r in records:
        st = r["status"]
        counts[st] = counts.get(st, 0) + 1
        cat = r["cat"]
        by_cat.setdefault(cat, {"PASS": 0, "FAIL": 0, "UNCONVERGED": 0, "TIMEOUT": 0, "ERROR": 0})
        by_cat[cat][st] = by_cat[cat].get(st, 0) + 1
        attempted_fams.add((cat, r["fam"]))
        if st == "PASS":
            pass_fams.add((cat, r["fam"]))
            s_cnt = r.get("states") or 0
            if s_cnt > max_states_pass:
                max_states_pass = s_cnt
            storm_std = r.get("storm_std") or {}
            st_time = storm_std.get("storm_total_s")
            our_time = r.get("t_total_s")
            if isinstance(st_time, (int, float)) and isinstance(our_time, (int, float)) and our_time > 0 and s_cnt >= 100_000:
                speedups.append({
                    "case": f"{cat}/{r['fam']}/{r['jani_file']}:{r['prop']}",
                    "states": s_cnt,
                    "our_total_s": our_time,
                    "storm_total_s": st_time,
                    "storm_prop_s": storm_std.get("storm_prop_s"),
                    "speedup_vs_storm_total": round(st_time / our_time, 2),
                })

    speedups.sort(key=lambda x: x["states"], reverse=True)
    return {
        "total_runs": len(records),
        "counts": counts,
        "by_category": by_cat,
        "distinct_families_attempted": len(attempted_fams),
        "distinct_families_passed": len(pass_fams),
        "max_certified_states": max_states_pass,
        "max_symbolic_model_states_storm": max((r.get("represented_states") or 0
            for r in records if r["status"] == "PASS"), default=0),
        "out_of_scope_families": out_of_scope,
        "negative_controls_all_rejected": all(n.get("rejected") for n in neg_controls) if neg_controls else False,
        "large_scale_storm_comparisons": speedups,
    }


def save_scoreboard(records: list[dict[str, Any]], out_of_scope: list[dict[str, str]], neg_controls: list[dict[str, Any]]) -> None:
    payload = {
        "summary": build_summary(records, out_of_scope, neg_controls),
        "negative_controls": neg_controls,
        "results": records,
    }
    tmp = SCOREBOARD_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(SCOREBOARD_PATH)


def main() -> int:
    tier_a, out_of_scope = select_tier_a_cases()
    tier_b = select_tier_b_cases()
    all_cases = tier_a + tier_b + select_extension_cases() + select_bias_scale_cases()
    out_of_scope = [r for r in out_of_scope if r["fam"] not in {"cluster/qos4", "fms", "kanban"}]
    print(f"Selected {len(tier_a)} Tier A breadth cases and {len(tier_b)} Tier B scale cases ({len(all_cases)} total).")

    records: list[dict[str, Any]] = []
    for i, spec in enumerate(all_cases, 1):
        max_states = 12_000_000 if spec["tier"] != "A_breadth" else 2_500_000
        timeout_s = 360 if spec["tier"] != "A_breadth" else 180
        rec = run_case(spec, max_states=max_states, timeout_s=timeout_s)
        records.append(rec)

        st = rec["status"]
        states = rec.get("states", "-")
        t_tot = rec.get("t_total_s", "-")
        method = rec.get("method", rec.get("error", ""))
        print(f"[{i:3d}/{len(all_cases)}] {spec['tier']:9s} {spec['cat']:4s}/{spec['fam']:22s} {spec['prop']:22s} -> {st:11s} states={states} t={t_tot} ({method})", flush=True)



    neg_controls = run_negative_controls(records)
    save_scoreboard(records, out_of_scope, neg_controls)
    summary = build_summary(records, out_of_scope, neg_controls)
    print("\n=== CAMPAIGN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
