# Foundations of Finite-Resource Causal Prediction

Monograph, Lean 4 formalization, Z3 SMT checks, and CPU/CUDA verification suites for **Foundations of Finite-Resource Causal Prediction: Memory, Time, Sensing, Compositional Bounds, and Verified Operator Enclosures** by Brett Bonner.

- **Monograph PDF:** [`causal-prediction-monograph/main.pdf`](causal-prediction-monograph/main.pdf)
- **LaTeX source:** [`causal-prediction-monograph/main.tex`](causal-prediction-monograph/main.tex)
- **Companion GPU LM-head library:** [`bbopen/exact-lm-head`](https://github.com/bbopen/exact-lm-head)

## What is in this repository

| Directory | Contents |
| --- | --- |
| `causal-prediction-monograph/` | Complete LaTeX source, TikZ figures, and compiled `main.pdf` (Sections 1 to 9, Appendices A to E, 41 numbered theorem-family results). |
| `supplement/terminal/` | 19 Lean 4 (`4.37.0-rc1` + `mathlib`) modules covering valid-answer sets, `FutureCompat`, RC and power-law memory frontiers, randomization, continuous inputs, compositional networks, uniformized positive-adjoint ODEs, and monotone fixpoints (zero `sorry`, zero custom axioms). |
| `supplement/numerics/` | 2 Lean 4 (`4.36.0`) modules (`IEEE754Directed.lean`, `PoissonTaylorCert.lean`) discharging IEEE-754 `binary64` directed rounding, `MulTree` binary squaring, and pure-kernel `LeanCert` bounds. |
| `supplement/` | 105 Z3 SMT obligations (`closed_cover/`, `favorable_classes/`), streaming benchmarks (`streaming_benchmark.py`), and rational cross-checks (`compositional_verify.py`, `homogeneous_spectrum.py`, `powerlaw_verify.py`, `relaxation_verify.py`). |
| `heat3d-verify/` | Directed-rounded OpenMP CPU and CUDA implementations for 3D diffusion (`HEAT01` through `HEAT05`, `HETERO100`, up to $10^6$ states). |
| `qvbs-verify/` | Directed-rounded CTMC/DTMC/MDP solvers, policy witnesses, symbolic verifiers (`qvbs-verify/symbolic/`), and 33-case shootout harness (`sota_bench.py`). |
| `research/` and `docs/research/` | Signed sparse-adjoint and oscillatory filter checks (`verify_signed_operators.py`, 16,960 checks), single-row INT8 CUDA argmax benchmark (`spark_int8_lm_head_kernel.py`), and Qwen4 SGLang, TensorFold, DeltaNet, and NWC FP8 boundary studies. |

## Building and verifying

### Build the monograph PDF

```sh
cd causal-prediction-monograph
pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

### Build the Lean 4 modules

```sh
cd supplement/terminal && lake build
cd ../numerics && lake build IEEE754Directed PoissonTaylorCert
```

### Run the Python and SMT verification suites

```sh
python3 supplement/streaming_benchmark.py
python3 supplement/compositional_verify.py
python3 supplement/favorable_classes/reproduce.py
python3 supplement/closed_cover/check.py
python3 research/verify_signed_operators.py
```

### Build the C++ and CUDA ODE verifiers

```sh
cd heat3d-verify
g++ -O3 -fopenmp -frounding-math heat3d_cpu.cpp -o heat3d_cpu
nvcc -O3 --fmad=false heat3d_gpu.cu -o heat3d_gpu
```

GPU benchmarks in `research/spark_int8_lm_head_kernel.py` and `research/qwen4_*` require local model weights configured via environment variables (`INKLING_CKPT`, `QWEN3_4B_DIR`, `QWEN3_06B_DIR`, `SPARK_SCRATCH_DIR`) and a CUDA-capable GPU. The QVBS benchmark suite in `qvbs-verify/bulk_solve.py` and `qvbs-verify/sota_bench.py` reads JANI models from `qvbs-verify/cache/` (omitted from git due to size).

## License

MIT License. See [`LICENSE`](LICENSE).
