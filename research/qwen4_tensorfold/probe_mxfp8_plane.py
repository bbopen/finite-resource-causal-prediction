"""Test lossless removal of the common top exponent bit from the stock E4M3 codes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from probe_bf16x import pack_mxfp8


def pack_and_check(codes):
    # A group encodes eight codes in seven bytes. Bit 6 (the top E4M3 exponent bit)
    # defaults to one on every lane. Exceptional groups carry an eighth byte.
    groups = codes.reshape(-1, 32, 8)
    upper = np.packbits((groups >> 6) & 1, axis=2, bitorder="little")[:, :, 0]
    exceptional = upper != 255
    masks = np.packbits(exceptional, axis=1, bitorder="little")
    counts = exceptional.sum(axis=1, dtype=np.uint32)
    starts = np.cumsum(counts, dtype=np.uint32) - counts
    residual = upper[exceptional]
    seven = (groups & 63) | ((groups >> 1) & 64)
    # Transpose the bits within each group to seven consecutive bit planes.
    compact = np.stack([np.packbits((seven >> bit) & 1, axis=2, bitorder="little")[:, :, 0]
                        for bit in range(7)], axis=-1)
    flags = np.unpackbits(masks, axis=1, bitorder="little").astype(bool)
    indices = starts[:, None] + flags.cumsum(axis=1, dtype=np.uint32) - 1
    plane = np.full(flags.shape, 255, dtype=np.uint8)
    plane[flags] = residual[indices[flags]]
    restored = np.unpackbits(plane[:, :, None], axis=2, bitorder="little") << 6
    for bit in range(7):
        restored |= np.unpackbits(compact[:, :, bit, None], axis=2, bitorder="little") << (bit if bit < 6 else 7)
    assert np.array_equal(restored, groups)
    return compact.nbytes + masks.nbytes + starts.nbytes + residual.nbytes, residual.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layers = []
    for path in sorted(args.weights.glob("*.dense")):
        native = torch.from_numpy(np.fromfile(path, dtype=np.uint8)).cuda()
        codes, scales = pack_mxfp8(native)
        size, exceptions = pack_and_check(codes.cpu().numpy())
        layers.append(dict(layer=int(path.stem), codes=codes.numel(), scale_bytes=scales.numel(),
                           packed_code_bytes=size, exceptional_groups=exceptions))
    assert len(layers) == 30
    args.output.write_text(json.dumps(layers, indent=2) + "\n")


if __name__ == "__main__":
    main()
