"""Measure upstream NWC layouts on the TensorFold MXFP8 byte stream."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from nwc.nwc_torch import NWCWeight, VERSION

from probe_bf16x import pack_mxfp8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layers = []
    for path in sorted(args.weights.glob("*.dense"), key=lambda p: int(p.stem)):
        native = torch.from_numpy(np.fromfile(path, dtype=np.uint8)).cuda()
        codes, scales = pack_mxfp8(native)
        # Undo packCodes' tile permutation. The last 64 rows are padding in stock qmmf.
        matrix = codes.permute(0, 2, 3, 1, 5, 6, 4, 7).reshape(-1, 2048)[:12352]
        histogram = np.bincount(matrix.cpu().numpy().ravel(), minlength=256)
        prob = histogram[histogram > 0] / histogram.sum()
        stats = dict(layer=int(path.stem), padded_codes=codes.numel(), scale_bytes=scales.numel(),
                     logical_codes=int(histogram.sum()), entropy_bits=float(-sum(prob * np.log2(prob))),
                     scales_sha256=hashlib.sha256(scales.cpu().numpy().tobytes()).hexdigest(), layouts=[])
        # NWC's dequant_fp8 returns the unscaled codes. The placeholder row scales are
        # unused by that decoder and excluded from the counts. Keep TensorFold scales verbatim.
        unit_scales = torch.ones(matrix.shape[0])
        for layout in (0, 1, 2):
            try:
                packed = NWCWeight(matrix.view(torch.float8_e4m3fn), elem="fp8", scale=unit_scales, layout=layout)
            except ValueError as exc:
                if layout != 2 or "more than 255 exceptions" not in str(exc):
                    raise
                stats["layouts"].append(dict(layout=layout, error=str(exc)))
                continue
            decoded, _ = packed.dequant_fp8()
            mismatches = int((decoded.view(torch.uint8) != matrix).sum().item())
            payload = {name: getattr(packed, name).nbytes for name in ("low", "data", "bases", "hdr", "lut")}
            stats["layouts"].append(dict(layout=layout, payload=payload, mismatches=mismatches))
            if mismatches:
                raise ValueError(f"Layer {path.stem}, layout {layout}: {mismatches} differing bytes")
        layers.append(stats)
    if len(layers) != 30:
        raise ValueError(f"Expected 30 projections, found {len(layers)}")
    result = dict(device=torch.cuda.get_device_name(), nwc_version=VERSION, layers=layers)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
