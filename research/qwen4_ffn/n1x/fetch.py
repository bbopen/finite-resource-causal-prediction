"""Download just the BF16 input projections from the pinned checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
BASE = f"https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/{REVISION}/"
PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\.(linear_attn\.in_proj_(?:qkv|z|b|a)|mlp\.shared_expert\.(?:gate_proj|up_proj))\.weight$")


def read_range(shard, start, end):
    url = BASE + shard + f"?bytes={start}-{end}"
    for attempt in range(4):
        try:
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req,timeout=60) as resp:
                assert resp.status == 206 and resp.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
                data = resp.read()
            assert len(data) == end-start+1
            return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch(root, shard):
    size = int.from_bytes(read_range(shard,0,7),"little")
    assert 0 < size < 100_000_000
    header = json.loads(read_range(shard,8,size+7))
    for name,tensor in header.items():
        if not PATTERN.fullmatch(name):
            continue
        assert tensor["dtype"] == "BF16"
        dest = root / (name+".bf16")
        lo,hi = tensor["data_offsets"]
        if dest.is_file() and dest.stat().st_size == hi-lo:
            continue
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(read_range(shard,8+size+lo,8+size+hi-1))
        tmp.replace(dest)
    print(shard,flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with urlopen(BASE+"model.safetensors.index.json") as r:
        index=json.load(r)["weight_map"]
    shards=sorted({s for k,s in index.items() if PATTERN.fullmatch(k)})
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda s:fetch(root,s),shards))
    assert len(list(root.glob("*.bf16"))) == 200
