"""Validate the request schedule and GPU ownership checks for a completed run."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import statistics
import sys


def load(path):
    with gzip.open(path, "rt") as stream:
        return stream.read()


def check(root):
    phases = [json.loads(load(root / (phase + "-requests.json.gz")))["runs"]
              for phase in ("trace", "serving")]
    requests = phases[0] + phases[1]
    assert len(requests) == 75
    extra = [json.loads(load(root / (phase + "-requests.json.gz")))["runs"]
             for phase in ("sustained", "context")]
    assert len(extra[0]) == 6 and len(extra[1]) == 27
    requests.extend(extra[0])
    requests.extend(extra[1])
    timed = [r for r in phases[1] if isinstance(r["round"], int)]
    assert len(timed) == 54
    shapes = {"count": 35, "prose": 16, "code": 19, "heapq": 3072}
    log = load(root / "schedule.log.gz").splitlines()
    first = next(i for i, l in enumerate(log) if '"POST /flush_cache' in l)
    log = log[first:]
    assert sum('"POST /flush_cache HTTP/1.1" 200' in line for line in log) == len(requests)
    assert sum('"POST /generate HTTP/1.1" 200' in line for line in log) == len(requests)
    assert not any("Cache not flushed" in line or re.search(r"#running-req: [2-9]", line)
                   for line in log)
    prefills = [re.search(r"#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#running-req: (\d+)", line)
                for line in log if "Prefill batch" in line]
    assert [m.groups() for m in prefills] == [
        ("1", str(shapes[r["prompt"]]), "0", "0") for r in requests
    ]
    checks = [json.loads(line) for line in load(root / "gpu-processes.jsonl.gz").splitlines()]
    assert all(row["own"] and not row["foreign"] for row in checks)
    assert checks[0]["time"] <= requests[0]["start_epoch"]
    assert requests[-1]["end_epoch"] <= checks[-1]["time"]
    gaps = [b["time"] - a["time"] for a,b in zip(checks, checks[1:])]
    step_ms = {mode: statistics.median(1000/r["tps"] for r in timed if r["mode"] == mode)
               for mode in ("stock", "dense", "packed")}
    # The final streamed event can be delivered close to the previous one.
    # Check that excluding the final interval gives the same paired conclusion.
    gains = {}
    for name, rows in (("short", timed), ("context", [r for r in extra[1] if isinstance(r["round"], int)])):
        groups = {}
        for r in rows:
            events = r["events"]
            first = next(e for e in events if e[0] == 1)
            last = next(e for e in events if e[0] == len(r["ids"])-1)
            groups.setdefault((r["prompt"], r["round"]), {})[r["mode"]] = (last[0]-1)/(last[1]-first[1])
        gains[name] = {base: statistics.median(g["packed"]/g[base]-1 for g in groups.values())
                       for base in ("stock", "dense")}
    return dict(requests=len(requests), timed_short=len(timed), timed_context=18,
                paired_gain_omitting_final_token=gains, gpu_samples=len(checks),
                first_sample_epoch=checks[0]["time"], last_sample_epoch=checks[-1]["time"],
                max_sampling_gap_seconds=max(gaps), foreign_gpu_samples=0,
                overlapping_requests=0, mode_counts=dict(Counter(r["mode"] for r in requests)),
                uninstrumented_median_ms_per_token=step_ms)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
