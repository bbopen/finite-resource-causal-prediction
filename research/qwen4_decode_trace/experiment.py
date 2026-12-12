"""Private SGLang endpoint driver, invoked in the benchmark container."""
import argparse
import itertools
import json
import os
from pathlib import Path
from time import perf_counter, time
from urllib.request import Request, urlopen

API = "http://127.0.0.1:25483"
ROOT = Path("/race")
PROMPTS = {
    "count": "Continue the list of consecutive integers in the same format.\n1, 2, 3, 4, 5, 6, 7, 8,",
    "prose": "Write a scene about two astronomers who disagree about a signal in their telescope data.",
    "code": "Write a Python function that merges two sorted iterators without materializing them. Include a short example.",
}


def request(prompt, mode, token_count, trial, input_ids=None):
    pending = ROOT / "mode.tmp"
    pending.write_text(mode)
    pending.replace(ROOT / "mode")
    with urlopen(Request(API + "/flush_cache", method="POST"), timeout=15) as response:
        response.read()
    model_input = {"text": PROMPTS[prompt]} if input_ids is None else {"input_ids": input_ids}
    payload = {**model_input, "stream": True,
               "sampling_params": {"temperature": 0, "sampling_seed": 234,
                                   "max_new_tokens": token_count, "ignore_eos": True}}
    req = Request(API + "/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    events = []
    ids = []
    done = False
    epoch_start = time()
    start = perf_counter()
    with urlopen(req, timeout=60) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                done = True
                break
            elapsed = perf_counter() - start
            item = json.loads(line[6:])
            current = item["output_ids"]
            assert current[:len(ids)] == ids
            ids = current
            info = item["meta_info"]
            events.append((len(ids), elapsed))
    assert done and len(ids) == token_count and info["cached_tokens"] == 0
    first = next(e for e in events if e[0] > 0)
    last = next(e for e in events if e[0] == len(ids))
    assert first[0] == 1
    return {"prompt": prompt, "mode": mode, "round": trial, "ids": ids, "events": events,
            "start_epoch": epoch_start, "end_epoch": time(), "ttft": first[1], "tps": (last[0] - first[0]) / (last[1] - first[1])}


def main(phase):
    modes = ("stock", "dense", "packed")
    prompts = list(PROMPTS)
    plan = []
    if phase == "trace":
        for mode in modes:
            plan.append(("count", mode, 32, "warmup"))
        for i in range(5):
            for j in range(3):
                plan.append((prompts[(i+j) % 3], "trace", 16, i))
    else:
        for prompt in prompts:
            plan.append((prompt, "audit", 96, "audit"))
        orders = list(itertools.permutations(modes))
        for i in range(6):
            for j in range(3):
                prompt = prompts[(i+j) % 3]
                for mode in orders[(i + prompts.index(prompt)*2) % 6]:
                    plan.append((prompt, mode, 96, i))
    rows = []
    for prompt, mode, n, trial in plan:
        row = request(prompt, mode, n, trial)
        rows.append(row)
        path = ROOT / (phase + "-requests.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"prompts": PROMPTS, "runs": rows}))
        os.replace(tmp, path)
        print(prompt, mode, trial, round(row["tps"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("trace", "serving"))
    main(parser.parse_args().phase)
