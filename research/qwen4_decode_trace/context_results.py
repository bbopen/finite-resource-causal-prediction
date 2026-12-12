"""Summarize the independent 3,072-token input check."""
import gzip
import json
from pathlib import Path
import statistics
import sys

from analyze_trace import analyze, describe, read


def summarize(root):
    with read(root / "context-requests.json.gz") as src:
        data = json.load(src)
    assert len(data["input_ids"]) == 3072
    rows = [row for row in data["runs"] if isinstance(row["round"], int)]
    assert len(rows) == 18
    rates = {}
    modes = ("stock", "dense", "packed")
    for m in modes:
        rates[m] = describe([r["tps"] for r in rows if r["mode"] == m])
    groups = [{r["mode"]: r for r in rows if r["round"] == i} for i in range(6)]
    assert all(set(g) == set(modes) for g in groups)
    assert all(len(r["ids"]) == 64 and r["events"][0][0] == 1 for r in rows)
    pairs = {}
    for new, old in (("dense", "stock"), ("packed", "stock"), ("packed", "dense")):
        ratios = [g[new]["tps"]/g[old]["tps"] - 1 for g in groups]
        pairs[f"{new}_vs_{old}"] = {**describe(ratios), "positive": sum(x>0 for x in ratios)}
    with read(root / "context-audit.jsonl.gz") as src:
        audit = [json.loads(line) for line in src]
    assert len(audit) == 63 and all(len(p) == 30 for p in audit)
    return dict(prompt_tokens=3072, timed_requests=len(rows), tok_s=rates, paired_gain=pairs,
                full_sequence_matches=sum(g["packed"]["ids"] == g["stock"]["ids"] for g in groups),
                distinct_stock_sequences=len({tuple(g["stock"]["ids"]) for g in groups}),
                audited_elements=len(audit)*30*12352, mismatches=sum(map(sum,audit)),
                trace=analyze(root/"context-trace.jsonl.gz", root/"context-requests.json.gz"))


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
