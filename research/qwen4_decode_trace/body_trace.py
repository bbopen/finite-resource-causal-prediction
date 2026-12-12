"""Capture timestamp kernels in an auxiliary copy of the stock decode graph."""
import contextlib
import ctypes
import functools
import json
from pathlib import Path

import torch

ROOT = Path("/race")
lib = ctypes.CDLL(str(ROOT / "stamp.so"))
lib.stamp.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.stamp.restype = None
buffer = None
labels = []


def mark(label):
    slot = len(labels)
    assert slot < buffer.numel()
    labels.append(label)
    lib.stamp(buffer.data_ptr() + 8 * slot, torch.cuda.current_stream().cuda_stream)


def wrap(original, label):
    @functools.wraps(original)
    def measure(*args, **kwargs):
        mark((label, "start"))
        value = original(*args, **kwargs)
        mark((label, "end"))
        return value
    return measure


@contextlib.contextmanager
def instrument(model):
    global buffer
    if buffer is None:
        buffer = torch.empty(2048, dtype=torch.int64, device="cuda")
    changes = []
    for name, module in model.named_modules():
        tag = name.rsplit(".", 1)[-1]
        targets = []
        if hasattr(module, "_run_ffn_stage"):
            targets.append(("_run_ffn_stage", "ffn"))
        if hasattr(module, "self_attention") and hasattr(module, "_run_ffn_stage"):
            targets.append(("self_attention", "full_attention"))
        if tag == "linear_attn":
            targets.extend([("forward", "deltanet"), ("_forward_input_proj", "gdn_input")])
        if name.endswith(".linear_attn.out_proj"):
            targets.append(("forward", "gdn_output"))
        if name.endswith(".mlp.experts"):
            targets.append(("forward", "routed_experts"))
        if tag == "logits_processor":
            targets.append(("forward", "logits"))
        for attr, label in targets:
            prior = module.__dict__.get(attr)
            setattr(module, attr, wrap(getattr(module, attr), (label, name)))
            changes.append((module, attr, prior))
    try:
        yield
    finally:
        for module, attr, prior in reversed(changes):
            if prior is None:
                delattr(module, attr)
            else:
                setattr(module, attr, prior)


def traced(run):
    @functools.wraps(run)
    def forward(*args, **kwargs):
        labels.clear()
        return wrap(run, ("graph", "forward"))(*args, **kwargs)
    return forward


def record():
    values = buffer[:len(labels)].cpu().tolist()
    with (ROOT / "trace.jsonl").open("a") as out:
        out.write(json.dumps(list(zip(labels, values))) + "\n")
