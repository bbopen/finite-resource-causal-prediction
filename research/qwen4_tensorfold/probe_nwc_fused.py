"""Compare fused NWC layout 1 with TensorFold's exact single-slice MXFP8 projection."""
import argparse
import ctypes
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from nwc.nwc_torch import NWCWeight, VERSION

from probe_bf16x import StockProjection, pack_mxfp8

FORMATS = {"raw_control": 0, "nwc": 1, "nwc_operand_order": 2, "nwc_stock_pipeline": 3}


def packed_planes(matrix):
    packed = NWCWeight(matrix.view(torch.float8_e4m3fn), elem="fp8", layout=1,
                       scale=torch.ones(matrix.shape[0]))
    decoded, _ = packed.dequant_fp8()
    if not torch.equal(decoded.view(torch.uint8), matrix):
        raise ValueError("Upstream NWC byte round-trip failed")
    return [getattr(packed, name) for name in ("data", "bases", "hdr", "low", "lut")]


def load_weights(paths):
    layers = []
    for path in paths:
        codes, scales = pack_mxfp8(torch.from_numpy(np.fromfile(path, dtype=np.uint8)).cuda())
        matrix = codes.permute(0, 2, 3, 1, 5, 6, 4, 7).reshape(-1, 2048)[:12352]
        # Physical NWC order q,h,p,pair -> stock column order h,p,q,pair.
        reordered = matrix.reshape(12352, 64, 2, 2, 4, 2).permute(0, 1, 4, 2, 3, 5).reshape_as(matrix)
        layers.append((codes, scales, packed_planes(matrix), packed_planes(reordered)))
    return layers


def make_graph(arm, warps, layers, x, y, stream, stock, fused):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for index, (codes, scales, canonical, reordered) in enumerate(layers):
            if arm == "stock":
                error = stock.launch(x.data_ptr(), codes.data_ptr(), scales.data_ptr(), y[index].data_ptr(),
                                     len(x), stream.cuda_stream)
            else:
                planes = canonical if arm == "nwc" else reordered
                ptrs = [t.data_ptr() for t in planes] if arm != "raw_control" else [None]*5
                error = fused(FORMATS[arm], warps, x.data_ptr(), codes.data_ptr() if arm == "raw_control" else None,
                              scales.data_ptr(), *ptrs, y[index].data_ptr(), len(x), stream.cuda_stream)
            if error:
                raise RuntimeError(f"{arm}, layer {index}, CUDA error {error}")
    return graph


def timed(graphs, blocks, replays):
    names = list(graphs)
    observations = []
    for block in range(blocks):
        rotation = block % len(names)
        order = names[rotation:] + names[:rotation]
        if (block // len(names)) % 2:
            order.reverse()
        for name in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            observations.append(dict(block=block, arm=name, ms=start.elapsed_time(end)/replays))
    return observations


def verify(graph, y, reference, label):
    y.fill_(float("nan"))
    graph.replay()
    mismatches = (y.view(torch.int16) != reference.view(torch.int16)).count_nonzero().item()
    if mismatches:
        max_error = (reference.float()-y.float()).abs().max().item()
        raise ValueError(f"{label}: {mismatches}/{y.numel()} output bit mismatches, max abs error {max_error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted((args.recipe / "weights").glob("*.dense"), key=lambda p: int(p.stem))
    if len(paths) != 30:
        raise ValueError("Expected all 30 checkpoint layers")
    weights = load_weights(paths)
    torch.cuda.synchronize()
    stock_path = args.recipe / "bin/fatbin/qmmf.fatbin"
    stock = StockProjection(stock_path)
    fused = ctypes.CDLL(str(args.library.resolve())).project_nwc
    ptr, c_int = ctypes.c_void_p, ctypes.c_int
    fused.argtypes = [c_int, c_int] + [ptr]*9 + [c_int, ptr]
    configs = {arm: ((2, 3, 4, 6) if arm == "nwc_stock_pipeline" else (4, 8, 16, -2, -4)) for arm in FORMATS}
    for arm, format_id in FORMATS.items():
        for w in configs[arm]:
            status = fused(format_id, w, *([None]*9), 0, None)
            if status:
                raise RuntimeError(f"Shared-memory setup failed for {format_id}/{w}: {status}")
    stream = torch.cuda.Stream()
    torch.manual_seed(204812352)
    results = []
    sizes = [sum(layer[1].nbytes + sum(t.nbytes for t in layer[i]) for layer in weights) for i in (2, 3)]
    with torch.cuda.stream(stream):
        for rows in (1, 4, 8, 16):
            x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
            y = torch.empty(30, rows, 12352, dtype=torch.bfloat16, device="cuda")
            candidates = {}
            sample = weights[::5]
            reference_graph = make_graph("stock", 0, sample, x, y, stream, stock, fused)
            reference_graph.replay()
            sample_y = y[:len(sample)]
            reference = sample_y.clone()
            for arm in FORMATS:
                for warps in configs[arm]:
                    graph = make_graph(arm, warps, sample, x, y, stream, stock, fused)
                    verify(graph, sample_y, reference, f"{arm}/{warps}, {rows} rows")
                    candidates[f"{arm}-{warps}"] = graph
            tuning = timed(candidates, 3, 2)
            selected = {}
            for arm in FORMATS:
                selected[arm] = min(configs[arm], key=lambda w: statistics.median(
                    v["ms"] for v in tuning if v["arm"] == f"{arm}-{w}"))
            graphs = {arm: make_graph(arm, w, weights, x, y, stream, stock, fused)
                      for arm, w in {"stock": 0, **selected}.items()}
            for case in range(2):
                if case:
                    x.normal_()
                graphs["stock"].replay()
                reference = y.clone()
                if not reference.isfinite().all() or reference.count_nonzero() == 0:
                    raise ValueError("Invalid stock reference")
                for arm in FORMATS:
                    verify(graphs[arm], y, reference, f"{arm}, {rows} rows, case {case}")
            observations = timed(graphs, 2*len(graphs), 3)
            results.append(dict(rows=rows, selected_config=selected, tuning=tuning, observations=observations,
                                compared_elements_per_fused_arm=2*y.numel(), bit_mismatches=0))
            print(rows, {a: round(statistics.median(o["ms"] for o in observations if o["arm"]==a), 3)
                         for a in graphs}, flush=True)
    output = dict(device=torch.cuda.get_device_name(), nwc_version=VERSION, layer_ids=[int(p.stem) for p in paths],
                  canonical_bytes=sizes[0], operand_order_bytes=sizes[1], stock_sha256=hashlib.sha256(
                      stock_path.read_bytes()).hexdigest(), results=results)
    args.output.write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
