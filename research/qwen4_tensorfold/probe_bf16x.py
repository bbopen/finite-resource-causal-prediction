"""Compare the Inkling bf16x reader with dense and packed Qwen4 CUDA kernels."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch


def encode(native):
    # qmmf stores two consecutive K16 fragments separately. bf16x places both at the same lane.
    tiles = native.reshape(-1, 32, 8, 2, 2, 32, 4).transpose(0, 2, 1, 3, 5, 4, 6)
    tiles = tiles.reshape(-1, 64, 32, 8)[:12352 // 8].reshape(-1, 32, 8)
    exp = ((tiles >> 7) & 255).astype(np.uint8)
    base = exp.min(axis=(1, 2))
    raw = exp.max(axis=(1, 2)) - base > 15
    header = base.astype('<u4') * ((1 << 23) | (1 << 7))
    header[raw] = np.arange(raw.sum(), dtype='<u4') | np.uint32(0x80000000)
    sm = (((tiles >> 8) & 128) | (tiles & 127)).astype(np.uint8)
    delta = exp - base[:, None, None]
    shifts = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype='<u4')
    offsets = np.bitwise_or.reduce((delta.astype('<u4') & 15) << shifts, axis=-1)
    offsets[raw] = 0
    sm[raw] = 0
    literal = tiles[raw].copy()
    pad = np.zeros((-388 * len(tiles)) % 256, dtype=np.uint8)
    buf = np.concatenate([a.view(np.uint8).ravel() for a in (sm, offsets, header, pad, literal)])
    # Read only the serialized bytes to check that pointers, fallback indices and both layouts agree.
    total = len(tiles)
    stored_sm = buf[:256*total].reshape(-1, 32, 8).astype(np.uint16)
    words = buf[256*total:384*total].view('<u4').reshape(-1, 32)
    heads = buf[384*total:388*total].view('<u4')
    decoded_exp = ((heads >> 7) & 255)[:, None, None] + ((words[:, :, None] >> shifts) & 15)
    decoded = ((stored_sm & 128) << 8) | (decoded_exp << 7) | (stored_sm & 127)
    is_raw = heads >> 31 != 0
    decoded[is_raw] = buf[388*total+len(pad):].view('<u2').reshape(-1, 32, 8)[heads[is_raw] & 0x7fffffff]
    assert np.array_equal(decoded, tiles)
    return buf, np.bincount(tiles.ravel(), minlength=65536), int(raw.sum())


def pack_mxfp8(native):
    # Invert packBf16, quantize each row's 32-wide groups, then apply packCodes and packScales.
    canonical = native.view(torch.bfloat16).reshape(-1, 32, 8, 4, 8, 4, 2, 2)
    matrix = canonical.permute(0, 2, 4, 1, 3, 6, 5, 7).reshape(-1, 2048)
    groups = matrix.float().reshape(-1, 64, 32)
    maximum = groups.abs().amax(dim=-1)
    mantissa, exponent = torch.frexp(maximum / 448)
    exponent = (exponent - (mantissa == 0.5).int()).clamp(-127, 127)
    exponent.masked_fill_(maximum == 0, 0)
    quant = torch.ldexp(groups, -exponent[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    codes = quant.reshape(-1, 8, 8, 32, 4, 2, 4, 2).permute(0, 3, 1, 2, 6, 4, 5, 7)
    scales = (exponent + 127).to(torch.uint8).reshape(-1, 64, 32, 2).transpose(1, 2)
    return codes.contiguous(), scales.contiguous()


class StockProjection:
    """Load the recipe's own MXFP8 fatbin with its plain 16x64, single K-slice launch."""
    def __init__(self, fatbin):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        self.kernel = ctypes.c_void_p()
        symbol = b"_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        assert self.driver.cuModuleLoad(ctypes.byref(self.module), bytes(fatbin)) == 0
        assert self.driver.cuModuleGetFunction(ctypes.byref(self.kernel), self.module, symbol) == 0

    def launch(self, x, codes, scales, y, m, stream):
        ptr = ctypes.c_void_p
        args = [ptr(x), ptr(codes), ptr(scales), ctypes.c_float(1), ptr(y), ptr(0)]
        args += [ctypes.c_int(i) for i in (m, 12352, 2048, 1, 12416, 2048, 1)]
        pointers = (ptr * len(args))(*[ctypes.addressof(a) for a in args])
        return self.driver.cuLaunchKernel(self.kernel, 193, 1, 1, 128, 1, 1, 25088,
                                          ptr(stream), pointers, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_build", type=Path)
    parser.add_argument("probe_build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pointer = ctypes.c_void_p
    orig = ctypes.CDLL(str(args.recipe_build / "kernels.so"))
    orig.proj.argtypes = [ctypes.c_int] + [pointer]*5 + [ctypes.c_int, pointer]
    probe = ctypes.CDLL(str(args.probe_build / "bf16x.so"))
    probe.bf16x.argtypes = [pointer]*3 + [ctypes.c_int, pointer]
    weights = []
    histogram = np.zeros(65536, dtype=np.int64)
    raw_tiles = payload = 0
    for path in sorted((args.recipe_build / "weights").glob("*.dense")):
        data = np.fromfile(path, dtype='<u2')
        packed, counts, raw = encode(data)
        histogram += counts
        raw_tiles += raw
        payload += packed.nbytes
        arrays = [data.view(np.uint8), *(np.fromfile(path.with_suffix(s), dtype=np.uint8)
                                        for s in (".low", ".ex", ".hdr")), packed]
        resident = [torch.from_numpy(a).cuda() for a in arrays]
        weights.append(resident + list(pack_mxfp8(resident[0])))
    assert len(weights) == 30
    torch.manual_seed(504)
    stream = torch.cuda.Stream()
    results = []
    stock = StockProjection(args.recipe_build / "bin/fatbin/qmmf.fatbin")
    arms = ("dense", "original_packed", "bf16x", "stock_mxfp8")
    stock_relative_rms = []
    checked = 0
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for rows in (1, 4, 8, 16):
            x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
            ys = torch.empty((30, rows, 12352), device="cuda", dtype=torch.bfloat16)
            graphs = {}
            expected = None
            for arm in arms:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for layer, layout in enumerate(weights):
                        dense, low, ex, hdr, packed, mx_codes, mx_scales = [t.data_ptr() for t in layout]
                        y = ys[layer].data_ptr()
                        if arm == "stock_mxfp8":
                            error = stock.launch(x.data_ptr(), mx_codes, mx_scales, y, rows, stream.cuda_stream)
                        elif arm == "bf16x":
                            error = probe.bf16x(x.data_ptr(), packed, y, rows, stream.cuda_stream)
                        else:
                            old = arm == "original_packed"
                            error = orig.proj(old, x.data_ptr(), low if old else dense, ex, hdr,
                                              y, rows, stream.cuda_stream)
                        if error:
                            raise RuntimeError(f"{arm} layer {layer} error {error}")
                graph.replay()
                if expected is None:
                    expected = ys.clone()
                elif arm == "stock_mxfp8":
                    relative_rms = ((ys.float() - expected.float()).norm() / expected.float().norm()).item()
                    assert 0 < relative_rms < 0.06, relative_rms
                    stock_relative_rms.append(relative_rms)
                else:
                    mismatch = (expected.view(torch.int16) != ys.view(torch.int16)).sum().item()
                    if mismatch:
                        raise RuntimeError(f"{arm} M={rows}: {mismatch} output bit mismatches")
                graphs[arm] = graph
            checked += ys.numel()
            orders = [tuple(arms[(i+j) % 4] for j in (0, 1, 3, 2)) for i in range(4)]
            for block, order in enumerate(orders + orders[::-1]):
                for arm in order:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(5):
                        graphs[arm].replay()
                    end.record()
                    end.synchronize()
                    results.append(dict(rows=rows, block=block, arm=arm,
                                        ms_per_30_layers=start.elapsed_time(end)/5))
    freq = histogram[histogram > 0] / histogram.sum()
    output = dict(device=torch.cuda.get_device_name(), weights=int(histogram.sum()),
                  empirical_word_entropy_bits=float(-sum(freq*np.log2(freq))),
                  bf16x_bytes=payload, raw_tiles=raw_tiles, checked_outputs_per_arm=checked,
                  stock_relative_rms_vs_bf16=stock_relative_rms, observations=results)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
