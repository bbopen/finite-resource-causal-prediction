"""Build the Inkling bf16x reader for the Qwen4 projection and its BF16 output."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("kernel_dir", type=Path, help="Inkling recipe's TensorFold/zig/kernels/cuda")
parser.add_argument("build", type=Path)
parser.add_argument("--ccbin", required=True)
args = parser.parse_args()
args.build.mkdir(exist_ok=True, parents=True)
source = (args.kernel_dir / "inkling2/bf16x.cuh").read_text()
old = "if (mode == 1) {"
assert source.count(old) == 1
source = source.replace(old, "if (mode == 3) out16[at] = __float2bfloat16_rn(y); else " + old)
(args.build / "projection_bf16x.cuh").write_text(source)
wrapper = args.build / "launch.cu"
wrapper.write_text("""
#include "projection_bf16x.cuh"

constexpr int N = 12352;
constexpr int K = 2048;

__global__ void projection(const uint16_t *x, const uint8_t *w, __nv_bfloat16 *y, int m) {
    ink2x::head<1, 2, 4>(x, K, m, w, (N/8)*(K/32), K/32, N/8, N, nullptr, 0, 3, y);
}

extern "C" int bf16x(const uint16_t *x, const uint8_t *w, __nv_bfloat16 *y, int m, cudaStream_t stream) {
    if (m < 1 || m > 16) return -1;
    using Tile = ink2x::Head<1, 2, 4>;
    constexpr int columns = Tile::WARPS * 2 * 8;
    projection<<<(N+columns-1)/columns, Tile::WARPS*32, Tile::SMEM, stream>>>(x, w, y, m);
    return cudaGetLastError();
}
""")
subprocess.run(["nvcc", "-arch=sm_121", "-ccbin", args.ccbin, "-std=c++20", "-O3",
                "--expt-relaxed-constexpr", "-shared", "-Xcompiler=-fPIC", "-I", str(args.kernel_dir),
                str(wrapper), "-o", str(args.build / "bf16x.so")], check=True)
