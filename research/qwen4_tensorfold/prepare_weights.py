"""Make the experimental weight layouts from the recipe's pinned FP8 checkpoint."""
from pathlib import Path
import json, os, sys, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qwen4_projection_codec"))
from bench import encode
from exact_lm_head.ops import pack_int8_bounds

model,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
index=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
keys=[k for k in index if k=="lm_head.weight" or ("model.language_model.layers." in k and ".linear_attn.in_proj_" in k and k.endswith(".weight"))]
headers={}
for shard in sorted({index[k] for k in keys}):
    with (model/shard).open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        headers[shard]=(8+n,json.loads(f.read(n)))
def read(k):
    file=index[k]; base,h=headers[file]; t=h[k]; lo,hi=t["data_offsets"]
    assert t["dtype"]=="BF16"
    return np.memmap(model/file,dtype="<u2",mode="r",offset=base+lo,shape=tuple(t["shape"]))
def layer_weights(i):
    keys=[f"model.language_model.layers.{i}.linear_attn.in_proj_{p}.weight" for p in ("qkv","z","b","a")]
    if keys[0] not in index: return
    w=np.concatenate([read(k) for k in keys]); n,k=w.shape
    assert (n,k)==(12352,2048)
    # TensorFold qmmf's [tileN,tileK,N8,K16,laneN,laneK,eHigh,eLow] layout.
    pad=np.pad(w,((0,(-n)%128),(0,0)))
    native=pad.reshape(-1,8,8,k//64,4,2,4,2).transpose(0,3,1,4,2,6,5,7).copy().reshape(-1)
    lo,ex,h,_=encode(native)
    for name,a in [("low",lo),("ex",ex),("hdr",h),("dense",native)]:
        a.tofile(out/f"{i}.{name}")
with ThreadPoolExecutor(2) as pool: list(pool.map(layer_weights,range(40)))
head=read("lm_head.weight")
head.tofile(out/"head")
w=torch.from_numpy(head.copy()).cuda().view(torch.bfloat16)
p=pack_int8_bounds(w,chunk_rows=2048)
for name,t in [("head.q",p.W_q),("head.s",p.scale),("head.r",p.radius)]: t.cpu().numpy().tofile(out/name)
print("Prepared 30 TensorFold projection layouts and vocabulary head.",flush=True)
