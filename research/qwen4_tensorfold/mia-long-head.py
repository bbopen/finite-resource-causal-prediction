"""Repeat only the 1024-token counting comparison using the same single-stream fixture."""
import argparse
import json
from pathlib import Path

import serve_bench

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--port", type=int, default=19347)
args = parser.parse_args()
serve_bench.API = f"http://127.0.0.1:{args.port}/v1/chat/completions"
for phase, pairs in [("long-head-warmup", ["AH"]), ("long-head", ["AH", "HA", "AH", "HA", "AH", "HA"])]:
    with (args.directory / f"{phase}.jsonl").open("x", buffering=1) as output:
        for block, pair in enumerate(pairs):
            for arm in pair:
                row = serve_bench.request("count", arm, block, 1024, args.directory / "mode", True, args.directory / "fast.log")
                assert row["usage"]["completion_tokens"] == 1024 and row["speculative"]["drafted"] > 0
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                print(phase, block, arm, row["tensorfold"]["tokens_per_second"], flush=True)
