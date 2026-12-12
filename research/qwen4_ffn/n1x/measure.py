"""Time all real projections for each stage independently, on the local CUDA device."""
import ctypes
import itertools
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "qwen4_projection_codec"))
from bench import Projection


def prepare(root, lib, stage):
    shared = stage == "shared"
    parts = ["mlp.shared_expert.gate_proj","mlp.shared_expert.up_proj"] if shared else [
        "linear_attn.in_proj_"+p for p in ("qkv","z","b","a")]
    ops = []
    for layer in range(40):
        files = [root/f"model.language_model.layers.{layer}.{part}.weight.bf16" for part in parts]
        if not files[0].exists():
            assert not shared and all(not p.exists() for p in files)
            continue
        w = np.concatenate([np.fromfile(p,dtype="<u2").reshape(-1,2048) for p in files])
        assert w.shape == ((1024 if shared else 12352),2048)
        ops.append(Projection(w,lib,layer,stage,matched=True))
    assert len(ops) == (40 if shared else 30)
    return ops


def invoke(op, label):
    if label in ("A","B"):
        return torch.nn.functional.linear(op.x,op.d)
    return op.run("packed-256" if label == "P" else "dense-256")


def measure(ops):
    parity = {"elements":0,"packed_dense_mismatches":0,"packed_pytorch_mismatches":0}
    for op in ops:
        for probe in range(10):
            if probe == 0:
                op.x.zero_()
            else:
                op.x.normal_()
            ref = invoke(op,"A")
            dense = invoke(op,"D").clone()
            packed = invoke(op,"P")
            parity["elements"] += ref.numel()
            parity["packed_dense_mismatches"] += (dense.view(torch.int16)!=packed.view(torch.int16)).sum().item()
            parity["packed_pytorch_mismatches"] += (ref.view(torch.int16)!=packed.view(torch.int16)).sum().item()
    assert parity["packed_dense_mismatches"] == 0
    graphs = {}
    for label in ("A","D","P"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for op in ops:
                invoke(op,label)
        graphs[label] = graph
    graphs["B"] = graphs["A"]
    for graph in graphs.values():
        for _ in range(8):
            graph.replay()
    torch.cuda.synchronize()
    # Four Williams sequences. Randomize their order separately in each half.
    design = ["ABPD","BDAP","DPBA","PADB"]
    rng = random.Random(20261205)
    orders = list(itertools.chain.from_iterable(rng.sample(design,4) for _ in range(2)))
    rows=[]
    for i,order in enumerate(orders):
        for label in order:
            stamps = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            start = time.time()
            stamps[0].record()
            for stamp in stamps[1:]:
                for _ in range(128):
                    graphs[label].replay()
                stamp.record()
            stamps[-1].synchronize()
            rows.append({"block":i,"label":label,"start":start,"end":time.time(),
                         "ms_per_sweep":[a.elapsed_time(b)/128 for a,b in zip(stamps,stamps[1:])]})
        print("finished block",i,flush=True)
    return {"parity":parity,"matrices":[op.stats for op in ops],"timings":rows,
            "ms_per_sweep_median":{l:median(sum(r["ms_per_sweep"])/4 for r in rows if r["label"] in labels)
                for l,labels in [("torch","AB"),("dense","D"),("packed","P")]}}


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:])
    torch.manual_seed(234)
    torch.set_num_threads(1)
    lib=ctypes.CDLL(str(root/"matched.so"))
    lib.run.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*2+[ctypes.c_void_p]
    info={"device":torch.cuda.get_device_name(),"torch":str(torch.__version__),"cuda":torch.version.cuda,
          "replays_per_window":128,"revision":"7d83fac3c8f038eebf69d6373e332853fb5001a7"}
    for stage in ("shared","deltanet"):
        print(stage,flush=True)
        info[stage]=measure(prepare(root,lib,stage))
        out.write_text(json.dumps(info,indent=2)+"\n")
        torch.cuda.empty_cache()
