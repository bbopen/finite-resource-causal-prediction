"""Compare CUDA generic-compressible and ordinary VMM with the same stock qmmf kernel."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from cuda.bindings import driver
import numpy as np
import torch

from probe_bf16x import StockProjection, pack_mxfp8


def checked(result):
    status, *outputs = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(status)
    if outputs:
        return outputs[0]


@contextmanager
def mapped_bytes(size, compression):
    props = driver.CUmemAllocationProp()
    props.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    props.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    props.location.id = torch.cuda.current_device()
    props.allocFlags.compressionType = compression
    granularity = checked(driver.cuMemGetAllocationGranularity(
        props, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
    rounded = ((size + granularity - 1) // granularity) * granularity
    handle = checked(driver.cuMemCreate(rounded, props, 0))
    try:
        granted = checked(driver.cuMemGetAllocationPropertiesFromHandle(handle)).allocFlags.compressionType
        if granted != compression:
            raise RuntimeError(f"Requested compression {compression}, granted {granted}")
        ptr = checked(driver.cuMemAddressReserve(rounded, 0, 0, 0))
        try:
            checked(driver.cuMemMap(ptr, rounded, 0, handle, 0))
            try:
                access = driver.CUmemAccessDesc()
                access.location = props.location
                access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                checked(driver.cuMemSetAccess(ptr, rounded, [access], 1))

                class Array:
                    __cuda_array_interface__ = dict(shape=(size,), typestr="|u1", data=(int(ptr), False),
                                                    version=3)

                tensor = torch.as_tensor(Array(), device="cuda")
                if tensor.data_ptr() != int(ptr):
                    raise RuntimeError("Imported VMM tensor has a different address")
                yield tensor, dict(requested=compression, granted=granted, granularity=granularity,
                                   allocated_bytes=rounded)
            finally:
                torch.cuda.synchronize()
                checked(driver.cuMemUnmap(ptr, rounded))
        finally:
            checked(driver.cuMemAddressFree(ptr, rounded))
    finally:
        checked(driver.cuMemRelease(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(4209)
    torch.empty(1, device="cuda")  # Make PyTorch's primary context current for the driver calls.
    dev = checked(driver.cuDeviceGet(torch.cuda.current_device()))
    attr = driver.CUdevice_attribute
    support = checked(driver.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev))
    de_mask = checked(driver.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK, dev))
    paths = sorted((args.build / "weights").glob("*.dense"), key=lambda p: int(p.stem))
    if len(paths) != 30:
        raise ValueError("Expected 30 projection weights")
    stock = StockProjection(args.build / "bin/fatbin/qmmf.fatbin")
    code_size = 12416 * 2048
    stride = code_size + code_size // 32
    size = len(paths) * stride
    observations = []
    checked_outputs = 0
    with mapped_bytes(size, 0) as (plain, a), mapped_bytes(size, 1) as (compressed, b):
        for i, path in enumerate(paths):
            codes, scales = pack_mxfp8(torch.from_numpy(np.fromfile(path, dtype=np.uint8)).cuda())
            offset = i * stride
            for buf in (plain, compressed):
                # Write through an SM kernel so both allocations get the same store path.
                torch.bitwise_xor(codes.flatten(), 0, out=buf[offset:offset + code_size])
                torch.bitwise_xor(scales.flatten(), 0, out=buf[offset + code_size:offset + stride])
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for rows in (1, 4, 8, 16):
                x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
                graphs = {}
                ys = {arm: torch.empty(len(paths), rows, 12352, device="cuda", dtype=torch.bfloat16)
                      for arm in ("ordinary", "compressible")}
                for arm, buf in (("ordinary", plain), ("compressible", compressed)):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        for i, y in enumerate(ys[arm].unbind()):
                            codes = buf.data_ptr() + i * stride
                            status = stock.launch(x.data_ptr(), codes, codes + code_size, y.data_ptr(),
                                                  rows, stream.cuda_stream)
                            if status:
                                raise RuntimeError(f"{arm} layer {i}, CUDA error {status}")
                    graphs[arm] = graph
                    for _ in range(3):
                        graph.replay()
                if not torch.equal(ys["ordinary"].view(torch.int16), ys["compressible"].view(torch.int16)):
                    raise ValueError(f"Different projection outputs for {rows} rows")
                checked_outputs += ys["ordinary"].numel()
                for block in range(12):
                    order = ("ordinary", "compressible") if block % 2 == 0 else ("compressible", "ordinary")
                    for arm in order:
                        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start.record()
                        for _ in range(5):
                            graphs[arm].replay()
                        end.record()
                        end.synchronize()
                        observations.append(dict(rows=rows, block=block, arm=arm,
                                                 ms_per_30_layers=start.elapsed_time(end) / 5))
    result = dict(device=torch.cuda.get_device_name(), generic_compression_supported=support,
                  decompression_algorithm_mask=de_mask, weight_bytes=size, ordinary=a, compressible=b,
                  checked_outputs=checked_outputs, observations=observations)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
