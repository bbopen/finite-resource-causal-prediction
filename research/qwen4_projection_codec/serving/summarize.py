"""Recompute throughput, sequence agreement and live element checks from raw streams."""
import argparse
import gzip
import json
import statistics
from pathlib import Path

MODES = ("stock", "dense", "packed")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return stream.read()
    return path.read_text()


def summarize(receipt, audit):
    document = json.loads(read(receipt))
    recorded = [row for row in document["runs"] if isinstance(row["round"], int)]
    groups = {}
    for row in recorded:
        key = (row["prompt"], row["round"])
        arm = groups.setdefault(key, {})
        assert row["mode"] in MODES and row["mode"] not in arm and 0 <= row["round"] < 6
        arm[row["mode"]] = row
    complete = {key: arm for key, arm in groups.items() if set(arm) == set(MODES)}
    timed = [row for arm in complete.values() for row in arm.values()]

    by_prompt = {}
    distinct = {}
    distinct_by_mode = {}
    matched = {}
    paired = {"dense": [], "packed": [], "packed_vs_dense": []}
    for prompt in document["prompts"]:
        rows = [r for r in timed if r["prompt"] == prompt]
        by_prompt[prompt] = {}
        distinct_by_mode[prompt] = {}
        distinct[prompt] = len({tuple(r["ids"]) for r in rows})
        matched[prompt] = {"dense": 0, "packed": 0}
        for mode in MODES:
            arm = [r for r in rows if r["mode"] == mode]
            assert arm
            for r in arm:
                assert len(r["ids"]) == 96
                first = next(e for e in r["events"] if e[0] > 0)
                last = next(e for e in r["events"] if e[0] == len(r["ids"]))
                rate = (last[0] - first[0]) / (last[1] - first[1])
                assert abs(rate - r["tps"]) < 1e-9
            by_prompt[prompt][mode] = statistics.median(r["tps"] for r in arm)
            distinct_by_mode[prompt][mode] = len({tuple(r["ids"]) for r in arm})
        for (name, _), peers in complete.items():
            if name != prompt:
                continue
            stock = peers["stock"]
            for mode in ("dense", "packed"):
                matched[prompt][mode] += peers[mode]["ids"] == stock["ids"]
                paired[mode].append(peers[mode]["tps"] / stock["tps"] - 1)
            paired["packed_vs_dense"].append(peers["packed"]["tps"] / peers["dense"]["tps"] - 1)

    probes = [json.loads(line) for line in read(audit).splitlines() if line]
    audit_rows = [r for r in document["runs"] if r["mode"] == "audit"]
    assert {r["prompt"] for r in audit_rows} == set(document["prompts"])
    assert len(audit_rows) == 3
    assert all(len(p) == 30 and all(isinstance(v, int) and 0 <= v <= 12352 for v in p) for p in probes)
    assert len(probes) == sum(len(r["ids"]) - 1 for r in audit_rows)
    rates = {m: [r["tps"] for r in timed if r["mode"] == m] for m in MODES}
    return {
        "planned_timed_requests": 54,
        "recorded_timed_requests": len(recorded),
        "timed_requests_in_complete_groups": len(timed),
        "excluded_incomplete_groups": [
            {"prompt": key[0], "round": key[1], "recorded_modes": list(arm)}
            for key, arm in groups.items() if key not in complete
        ],
        "median_tok_s": {m: statistics.median(v) for m, v in rates.items()},
        "by_prompt": by_prompt,
        "matched_stock_packed_pairs": sum(x["packed"] for x in matched.values()),
        "matched_stock_dense_pairs": sum(x["dense"] for x in matched.values()),
        "matched_stock_pairs_by_prompt": matched,
        "total_pairs": len(paired["packed"]),
        "distinct_sequences_per_prompt": distinct,
        "distinct_sequences_per_prompt_by_mode": distinct_by_mode,
        "paired_gains": {m: {"median": statistics.median(v), "min": min(v), "max": max(v),
                             "positive_pairs": sum(x > 0 for x in v)} for m, v in paired.items()},
        "mismatch_count": sum(map(sum, probes)),
        "live_projections": len(probes) * 30,
        "live_BF16_values": len(probes) * 30 * 12352,
        "audit_steps": len(probes),
        "ttft_median_ms": {m: 1000 * statistics.median(r["ttft"] for r in timed if r["mode"] == m)
                           for m in MODES},
        "tok_s_range": {m: [min(v), max(v)] for m, v in rates.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.receipt, args.audit), indent=2))
