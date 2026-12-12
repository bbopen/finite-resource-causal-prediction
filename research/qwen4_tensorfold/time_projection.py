"""Measure dense and packed BF16 projections at fixed M with the same inputs and tiles."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.build / "kernels.so"))
    lib.proj.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
    files = sorted((args.build / "weights").glob("*.dense"))
    assert len(files) == 30
    weights = [
        [torch.from_numpy(np.fromfile(path.with_suffix(suffix), dtype=np.uint8)).cuda()
         for suffix in (".dense", ".low", ".ex", ".hdr")]
        for path in files
    ]
    torch.manual_seed(504)
    observations = []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for rows in (1, 4, 8, 16):
            x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
            y = torch.empty((rows, 12352), dtype=torch.bfloat16, device="cuda")
            graphs = []
            outputs = []
            for mode in (0, 1):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for layout in weights:
                        pointers = [x.data_ptr(), layout[mode].data_ptr(), layout[2].data_ptr(),
                                    layout[3].data_ptr(), y.data_ptr()]
                        error = lib.proj(mode, *pointers, rows, stream.cuda_stream)
                        if error:
                            raise RuntimeError(f"CUDA launch returned {error}")
                graph.replay()
                outputs.append(y.clone())
                graphs.append(graph)
            assert torch.equal(*outputs)
            for block in range(6):
                for mode in (block % 2, 1 - block % 2):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(5):
                        graphs[mode].replay()
                    end.record()
                    end.synchronize()
                    observations.append(dict(rows=rows, block=block, packed=bool(mode),
                                             ms_per_30_layers=start.elapsed_time(end) / 5))
    args.output.write_text(json.dumps(observations, indent=2) + "\n")


if __name__ == "__main__":
    main()
