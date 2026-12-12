"""Replay the proof checks and numerical experiments, then tally their Z3 records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Each section is independent. Within a section, generators precede their consumers.
STEPS = {
    "stream": ("verify.py",),
    "uncertain": ("check_z3.py", "machine.py", "clocked.py"),
    "frontier": ("frontier.py", "runner.py"),
    "discovery": ("discover.py", "verify.py", "encoder.py", "proof_checks.py", "holder_check.py"),
    "local": ("check.py", "examples.py", "mesh_floor.py"),
    "factor": ("check.py", "reprojection.py"),
}

# Each tuple gives the JSON artifact and, if needed, its solver-record field.
RECORDS = {
    "stream": (("results.json", "z3"),),
    "uncertain": (("z3_results.json", "queries"),),
    "frontier": (("z3_results.json", "queries"),),
    "discovery": (("z3_results.json", None), ("holder_results.json", None)),
    "local": (("z3_results.json", "queries"),),
    "factor": (("results.json", "z3"), ("reprojection_results.json", "z3")),
}


def solver_counts(section, directory=ROOT):
    counts = Counter()
    for filename, key in RECORDS[section]:
        data = json.loads((directory / section / filename).read_text())
        rows = data if key is None else data[key]
        if not rows:
            raise ValueError(f"Empty solver log in {section}/{filename}")
        for record in rows.values() if isinstance(rows, dict) else rows:
            status = record if isinstance(record, str) else record.get("result", record.get("status"))
            if status not in {"sat", "unsat"}:
                raise ValueError(f"Unresolved solver status {status!r} in {section}/{filename}")
            counts[status] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=STEPS, metavar="SECTION",
                        help="select one or more of " + ", ".join(STEPS))
    parser.add_argument("--counts-only", action="store_true",
                        help="read existing solver logs without rerunning checks or experiments")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.only or STEPS))
    if not args.counts_only:
        if not __debug__:
            parser.error("Use normal Python mode so verification assertions are active.")
        for section in selected:
            for name in STEPS[section]:
                print(f"Running {section}/{name}", flush=True)
                subprocess.run([sys.executable, "-E", name], cwd=ROOT / section, check=True)
    totals = Counter()
    print("\nRecorded Z3 results          UNSAT   SAT   total")
    for section in selected:
        counts = solver_counts(section)
        totals.update(counts)
        print(f"{section:28} {counts['unsat']:5} {counts['sat']:5} {sum(counts.values()):7}")
    print(f"{'Total':28} {totals['unsat']:5} {totals['sat']:5} {sum(totals.values()):7}")


if __name__ == "__main__":
    main()
