"""Build the fused NWC kernels against the pinned NWC and TensorFold CUDA sources."""
import argparse
import hashlib
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tensorfold_cuda", type=Path)
parser.add_argument("nwc_src", type=Path)
parser.add_argument("build", type=Path)
parser.add_argument("--ccbin", required=True)
args = parser.parse_args()
args.build.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source revision mismatch: {path}")
    return data.decode()


qmmf = pinned(args.tensorfold_cuda / "qmmf.cu", "46d37d3bf90976d6e6e54a8e1a0c5eab7be3e06dbf056f4a771a36d2478eae3b")
body = pinned(args.tensorfold_cuda / "qmmf_body.cuh", "a6da2f6fc8c156f1f2062f6d69aa3d997b2dc6cd1633dcc908e9ff05bd06546f")
pinned(args.nwc_src / "csrc/nwc_ops.cu", "163f27d4dfb1943931523ff47715ae864dda8c60ad3038dd64a7dfef1aa174a7")
# Pull in the original tile definitions without instantiating unrelated kernels.
prefix = qmmf[:qmmf.index("template <int MODE, int BM, int BN, int WM, int WN, int STAGES, bool F32")]
(args.build / "qmmf_types.cuh").write_text(prefix + "}\n")
body_path = args.build / "qmmf_nwc_body.cuh"
body_path.write_text(body)
subprocess.run(["patch", "--silent", str(body_path.resolve()), str(here / "qmmf_nwc_body.patch")], check=True)
subprocess.run(["nvcc", "-ccbin", args.ccbin, "-arch=sm_121", "-std=c++17", "-O3", "-shared",
                "-Xcompiler=-fPIC", "-I", str(args.tensorfold_cuda), "-I", str(args.build),
                "-I", str(args.nwc_src / "csrc"), str(here / "nwc_projection.cu"),
                "-o", str(args.build / "projection.so")], check=True)
