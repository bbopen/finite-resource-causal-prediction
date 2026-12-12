"""Measure component times at the same generation length as the timed requests."""
import json

from experiment import PROMPTS, ROOT, request

if __name__ == "__main__":
    rows = []
    for i in range(2):
        for prompt in PROMPTS:
            rows.append(request(prompt, "trace", 96, i))
            (ROOT / "sustained-requests.json").write_text(json.dumps({"runs": rows}))
            print(prompt, i, round(rows[-1]["tps"], 2), flush=True)
