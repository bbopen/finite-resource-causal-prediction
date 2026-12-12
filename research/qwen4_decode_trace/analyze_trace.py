"""Partition the traced forward span, keeping nested expert timings separate."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def per_step(stamps):
    times = defaultdict(dict)
    for (key, edge), stamp in stamps:
        key = tuple(key)
        assert edge not in times[key], key
        times[key][edge] = stamp
    totals = Counter()
    starts = []
    counts = Counter()
    for (kind, name), edges in times.items():
        first, last = edges["start"], edges["end"]
        assert last >= first > 0
        totals[kind] += (last - first) / 1e6
        counts[kind] += 1
        if kind in ("deltanet", "full_attention", "ffn", "logits"):
            starts.append((first, last, kind))
    ordered = sorted(starts)
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
    assert counts["deltanet"] == counts["gdn_input"] == counts["gdn_output"] == 30
    assert counts["ffn"] == 40 and counts["full_attention"] == 10 and counts["logits"] == 1
    for (kind, name), edges in times.items():
        if kind in ("gdn_input", "gdn_output", "routed_experts"):
            parent = ("ffn", name.rsplit(".mlp.experts", 1)[0]) if kind == "routed_experts" else (
                "deltanet", name.removesuffix(".out_proj"))
            assert times[parent]["start"] <= edges["start"] <= edges["end"] <= times[parent]["end"]
    spans = {
        "DeltaNet input projections": totals["gdn_input"],
        "DeltaNet output projections": totals["gdn_output"],
        "Other DeltaNet operations": totals["deltanet"] - totals["gdn_input"] - totals["gdn_output"],
        "Feed-forward stages including MoE": totals["ffn"],
        "Full-attention stages": totals["full_attention"],
        "Logits processing including stock head": totals["logits"],
        "Remaining model-forward time": totals["graph"] - sum(totals[k] for k in
                                                            ("deltanet", "ffn", "full_attention", "logits")),
    }
    assert min(spans.values()) >= 0
    return spans, dict(totals), dict(counts)


def describe(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values))


def analyze(path, requests):
    with read(path) as src:
        steps = [per_step(json.loads(line)) for line in src]
    with read(requests) as src:
        traced = [r for r in json.load(src)["runs"] if r["mode"] == "trace"]
    assert len(steps) == sum(len(r["ids"]) - 1 for r in traced) and traced
    groups = defaultdict(list)
    shares = defaultdict(list)
    request_total = []
    by_round = defaultdict(list)
    offset = 0
    for r in traced:
        n = len(r["ids"]) - 1
        subset = steps[offset:offset+n]
        by_round[r["round"]].extend(subset)
        request_total.append(statistics.median(x[1]["graph"] for x in subset))
        for name in subset[0][0]:
            groups[name].append(statistics.median(x[0][name] for x in subset))
            shares[name].append(statistics.median(x[0][name] / x[1]["graph"] for x in subset))
        offset += n
    assert all(row[2] == steps[0][2] for row in steps)
    round_medians = {
        trial: {"forward_ms": statistics.median(row[1]["graph"] for row in samples),
                "routed_expert_ms": statistics.median(row[1].get("routed_experts", 0) for row in samples),
                "component_ms": {name: statistics.median(row[0][name] for row in samples) for name in groups}}
        for trial, samples in by_round.items()
    }
    return dict(by_round=round_medians, steps=len(steps), requests=len(traced), per_step_counts=steps[0][2],
                component_ms={k:describe(v) for k,v in groups.items()},
                component_fraction={k:describe(v) for k,v in shares.items()},
                request_median_forward_ms=describe(request_total),
                whole_forward_ms=describe([s[1]["graph"] for s in steps]),
                routed_expert_module_ms=describe([s[1]["routed_experts"] for s in steps])
                if "routed_experts" in steps[0][2] else None)


if __name__ == "__main__":
    print(json.dumps(analyze(*map(Path, sys.argv[1:])), indent=2))
