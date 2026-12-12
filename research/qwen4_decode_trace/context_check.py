"""Repeat the trace and paired experiment with a 3,072-token code prompt."""
import heapq
import inspect
import itertools
import json
from transformers import AutoTokenizer

from experiment import ROOT, request


def main():
    tokenizer = AutoTokenizer.from_pretrained("/models/Qwen4-35B-A3B-NVFP4", trust_remote_code=True)
    prefix = tokenizer.encode("Review this Python module.\n\n", add_special_tokens=False)
    code = tokenizer.encode(inspect.getsource(heapq), add_special_tokens=False)
    suffix = tokenizer.encode("\n\nExplain how a heap is restored after removing its smallest value.",
                              add_special_tokens=False)
    ids = prefix + code[:3072-len(prefix)-len(suffix)] + suffix
    assert len(ids) == 3072
    modes = ("stock", "dense", "packed")
    runs = []
    def record(mode, n, trial):
        row = request("heapq", mode, n, trial, input_ids=ids)
        runs.append(row)
        (ROOT / "context-requests.json").write_text(json.dumps({"input_ids": ids, "runs": runs}))
        print(mode, trial, round(row["tps"], 2), flush=True)
    for mode in modes:
        record(mode, 16, "warmup")
    for i in range(5):
        record("trace", 16, "trace")
    record("audit", 64, "audit")
    for i, order in enumerate(itertools.permutations(modes)):
        for mode in order:
            record(mode, 64, i)


if __name__ == "__main__":
    main()
