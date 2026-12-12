"""Record foreign GPU compute processes and the benchmark's own GPU PIDs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

container, directory = sys.argv[1:]
root = Path(directory)
with (root / "gpu-processes.jsonl").open("x", buffering=1) as log:
    while not (root / "monitor.done").exists():
        gpu_text = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name",
                                            "--format=csv,noheader"], text=True)
        members = subprocess.check_output(["docker", "top", container, "-eo", "pid"], text=True)
        pids = set(members.split()[1:])
        active = {r[0].strip(): r[1].strip() for r in csv.reader(gpu_text.splitlines()) if len(r) == 2}
        log.write(json.dumps({"time": time.time(), "own": sorted(set(active) & pids),
                              "foreign": {k:v for k,v in active.items() if k not in pids}}) + "\n")
        time.sleep(0.5)
