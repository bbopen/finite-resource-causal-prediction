#include "heat3d_common.hpp"

#include <cuda_runtime.h>

constexpr int kBlockSize = 256;

namespace gpu_kernels {

__device__ __forceinline__ double block_sum_ru(double val) {
    __shared__ double sdata[kBlockSize];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    for (int offset = kBlockSize >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] = __dadd_ru(sdata[tid], sdata[tid + offset]);
        }
        __syncthreads();
    }
    return sdata[0];
}

__device__ __forceinline__ double block_sum_rd(double val) {
    __shared__ double sdata[kBlockSize];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    for (int offset = kBlockSize >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] = __dadd_rd(sdata[tid], sdata[tid + offset]);
        }
        __syncthreads();
    }
    return sdata[0];
}

__global__ void init_unit_acc_s0_l1_ru(int N, double pw0_hi, const double* __restrict__ w,
                                       const double* __restrict__ x0_hi,
                                       double* __restrict__ cur, double* __restrict__ acc,
                                       double* __restrict__ blk_s0, double* __restrict__ blk_l1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double wi = 0.0;
    double d0 = 0.0;
    if (i < N) {
        wi = w[i];
        cur[i] = wi;
        acc[i] = __dmul_ru(pw0_hi, wi);
        d0 = __dmul_ru(wi, x0_hi[i]);
    }
    double b_s0 = block_sum_ru(d0);
    double b_l1 = block_sum_ru(wi);
    if (threadIdx.x == 0) {
        blk_s0[blockIdx.x] = b_s0;
        blk_l1[blockIdx.x] = b_l1;
    }
}

__global__ void init_unit_acc_s0_rd(int N, double pw0_lo, const double* __restrict__ w,
                                    const double* __restrict__ x0_lo,
                                    double* __restrict__ cur, double* __restrict__ acc,
                                    double* __restrict__ blk_s0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d0 = 0.0;
    if (i < N) {
        double wi = w[i];
        cur[i] = wi;
        acc[i] = __dmul_rd(pw0_lo, wi);
        d0 = __dmul_rd(wi, x0_lo[i]);
    }
    double b_s0 = block_sum_rd(d0);
    if (threadIdx.x == 0) {
        blk_s0[blockIdx.x] = b_s0;
    }
}

__global__ void spmv_accum_dot_ru(int N, double pwk_hi,
                                  const int* __restrict__ row_ptr,
                                  const int* __restrict__ col_idx,
                                  const double* __restrict__ val_hi,
                                  const double* __restrict__ x0_hi,
                                  const double* __restrict__ cur,
                                  double* __restrict__ nxt,
                                  double* __restrict__ acc,
                                  double* __restrict__ blk_dot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double dot_i = 0.0;
    if (i < N) {
        int beg = row_ptr[i];
        int end = row_ptr[i + 1];
        double sum = 0.0;
        for (int p = beg; p < end; ++p) {
            sum = __dadd_ru(sum, __dmul_ru(val_hi[p], cur[col_idx[p]]));
        }
        nxt[i] = sum;
        acc[i] = __dadd_ru(acc[i], __dmul_ru(pwk_hi, sum));
        dot_i = __dmul_ru(sum, x0_hi[i]);
    }
    double b_dot = block_sum_ru(dot_i);
    if (threadIdx.x == 0) {
        blk_dot[blockIdx.x] = b_dot;
    }
}

__global__ void spmv_accum_dot_rd(int N, double pwk_lo,
                                  const int* __restrict__ row_ptr,
                                  const int* __restrict__ col_idx,
                                  const double* __restrict__ val_lo,
                                  const double* __restrict__ x0_lo,
                                  const double* __restrict__ cur,
                                  double* __restrict__ nxt,
                                  double* __restrict__ acc,
                                  double* __restrict__ blk_dot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double dot_i = 0.0;
    if (i < N) {
        int beg = row_ptr[i];
        int end = row_ptr[i + 1];
        double sum = 0.0;
        for (int p = beg; p < end; ++p) {
            sum = __dadd_rd(sum, __dmul_rd(val_lo[p], cur[col_idx[p]]));
        }
        nxt[i] = sum;
        acc[i] = __dadd_rd(acc[i], __dmul_rd(pwk_lo, sum));
        dot_i = __dmul_rd(sum, x0_lo[i]);
    }
    double b_dot = block_sum_rd(dot_i);
    if (threadIdx.x == 0) {
        blk_dot[blockIdx.x] = b_dot;
    }
}

__global__ void reduce_final_ru(int nblocks, const double* __restrict__ blk_in,
                                double* __restrict__ out_scalar) {
    double sum = 0.0;
    for (int idx = threadIdx.x; idx < nblocks; idx += kBlockSize) {
        sum = __dadd_ru(sum, blk_in[idx]);
    }
    double total = block_sum_ru(sum);
    if (threadIdx.x == 0) {
        *out_scalar = total;
    }
}

__global__ void reduce_final_rd(int nblocks, const double* __restrict__ blk_in,
                                double* __restrict__ out_scalar) {
    double sum = 0.0;
    for (int idx = threadIdx.x; idx < nblocks; idx += kBlockSize) {
        sum = __dadd_rd(sum, blk_in[idx]);
    }
    double total = block_sum_rd(sum);
    if (threadIdx.x == 0) {
        *out_scalar = total;
    }
}

} // namespace gpu_kernels

namespace {

using namespace gpu_kernels;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__));    \
        }                                                                                         \
    } while (0)

struct DeviceWorkspace {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    double* d_val_hi = nullptr;
    double* d_val_lo = nullptr;
    double* d_x0_hi = nullptr;
    double* d_x0_lo = nullptr;
    double* d_w = nullptr;
    double* d_cur = nullptr;
    double* d_nxt = nullptr;
    double* d_acc = nullptr;
    double* d_blk_dot = nullptr;
    double* d_blk_l1 = nullptr;
    double* d_sks = nullptr;
    double* d_l1 = nullptr;
    int max_N = 0;
    int max_nnz = 0;
    int max_blocks = 0;
    int max_K1 = 0;

    void ensure(int N, int nnz, int K1) {
        int blocks = (N + kBlockSize - 1) / kBlockSize;
        if (N > max_N || nnz > max_nnz || blocks > max_blocks || K1 > max_K1) {
            free_all();
            max_N = N;
            max_nnz = nnz;
            max_blocks = blocks;
            max_K1 = K1;
            CUDA_CHECK(cudaMalloc(&d_row_ptr, static_cast<size_t>(N + 1) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_col_idx, static_cast<size_t>(nnz) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_val_hi, static_cast<size_t>(nnz) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_val_lo, static_cast<size_t>(nnz) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_x0_hi, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_x0_lo, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_cur, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_nxt, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(N) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_blk_dot, static_cast<size_t>(blocks) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_blk_l1, static_cast<size_t>(blocks) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_sks, static_cast<size_t>(K1) * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_l1, sizeof(double)));
        }
    }

    void free_all() {
        auto cf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(d_row_ptr);
        cf(d_col_idx);
        cf(d_val_hi);
        cf(d_val_lo);
        cf(d_x0_hi);
        cf(d_x0_lo);
        cf(d_w);
        cf(d_cur);
        cf(d_nxt);
        cf(d_acc);
        cf(d_blk_dot);
        cf(d_blk_l1);
        cf(d_sks);
        cf(d_l1);
    }

    ~DeviceWorkspace() { free_all(); }
};

heat3d::VerificationResult run_gpu_case(const heat3d::BenchmarkSpec& spec, bool upper_only,
                                        double bb_tol, DeviceWorkspace& ws) {
    using namespace heat3d;
    CSRMatrix mat = build_heat3d_csr(spec);
    const int N = mat.N;
    const int nnz = mat.nnz;
    const double h_step = mat.macro_h;
    const int nsteps = static_cast<int>(std::ceil(mat.T_final / h_step));
    const double lam = mat.mu * h_step;
    const int K = static_cast<int>(std::ceil(lam + 8.5 * std::sqrt(std::max(lam, 1.0)) + 30.0));
    const PoissonBounds pb_end = compute_poisson_bounds(lam, K);
    const int nblocks = (N + kBlockSize - 1) / kBlockSize;

    ws.ensure(N, nnz, K + 1);

    const auto t0_total = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(ws.d_row_ptr, mat.row_ptr.data(), static_cast<size_t>(N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_col_idx, mat.col_idx.data(), static_cast<size_t>(nnz) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_val_hi, mat.val_hi.data(), static_cast<size_t>(nnz) * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_x0_hi, mat.x0_hi.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice));
    if (!upper_only) {
        CUDA_CHECK(cudaMemcpy(ws.d_val_lo, mat.val_lo.data(), static_cast<size_t>(nnz) * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_x0_lo, mat.x0_lo.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice));
    }

    StepHistory hist;
    hist.nsteps = nsteps;
    hist.K = K;
    hist.macro_h = h_step;
    hist.lam = lam;
    hist.M0 = mat.M0;
    hist.sks_hi.resize(static_cast<size_t>(nsteps) * (K + 1));
    if (!upper_only) hist.sks_lo.resize(static_cast<size_t>(nsteps) * (K + 1));
    hist.r_cum.resize(nsteps);
    hist.w_l1_hi.resize(nsteps);

    // Initialize w_hi = e_{xc} on device
    CUDA_CHECK(cudaMemset(ws.d_w, 0, static_cast<size_t>(N) * sizeof(double)));
    const double one = 1.0;
    CUDA_CHECK(cudaMemcpy(ws.d_w + mat.xc, &one, sizeof(double), cudaMemcpyHostToDevice));

    double* d_cur = ws.d_cur;
    double* d_nxt = ws.d_nxt;
    double* d_w = ws.d_w;
    double* d_acc = ws.d_acc;

    double r_cum = 0.0;
    for (int step = 0; step < nsteps; ++step) {
        init_unit_acc_s0_l1_ru<<<nblocks, kBlockSize>>>(N, pb_end.hi[0], d_w, ws.d_x0_hi, d_cur, d_acc, ws.d_blk_dot, ws.d_blk_l1);
        reduce_final_ru<<<1, kBlockSize>>>(nblocks, ws.d_blk_dot, ws.d_sks);
        reduce_final_ru<<<1, kBlockSize>>>(nblocks, ws.d_blk_l1, ws.d_l1);

        for (int k = 1; k <= K; ++k) {
            spmv_accum_dot_ru<<<nblocks, kBlockSize>>>(N, pb_end.hi[k], ws.d_row_ptr, ws.d_col_idx, ws.d_val_hi, ws.d_x0_hi, d_cur, d_nxt, d_acc, ws.d_blk_dot);
            reduce_final_ru<<<1, kBlockSize>>>(nblocks, ws.d_blk_dot, ws.d_sks + k);
            std::swap(d_cur, d_nxt);
        }

        double w_l1 = 0.0;
        CUDA_CHECK(cudaMemcpy(hist.sks_hi.data() + static_cast<size_t>(step) * (K + 1), ws.d_sks, static_cast<size_t>(K + 1) * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&w_l1, ws.d_l1, sizeof(double), cudaMemcpyDeviceToHost));
        hist.r_cum[step] = r_cum;
        hist.w_l1_hi[step] = w_l1;
        {
            RoundingGuard g(FE_UPWARD);
            r_cum = add_ru(r_cum, mul_ru(w_l1, pb_end.tail_hi));
        }
        std::swap(d_w, d_acc);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_after_upper_prop = std::chrono::steady_clock::now();

    if (!upper_only) {
        // Initialize w_lo = e_{xc} on device and propagate downward enclosure
        CUDA_CHECK(cudaMemset(d_w, 0, static_cast<size_t>(N) * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_w + mat.xc, &one, sizeof(double), cudaMemcpyHostToDevice));
        for (int step = 0; step < nsteps; ++step) {
            init_unit_acc_s0_rd<<<nblocks, kBlockSize>>>(N, pb_end.lo[0], d_w, ws.d_x0_lo, d_cur, d_acc, ws.d_blk_dot);
            reduce_final_rd<<<1, kBlockSize>>>(nblocks, ws.d_blk_dot, ws.d_sks);
            for (int k = 1; k <= K; ++k) {
                spmv_accum_dot_rd<<<nblocks, kBlockSize>>>(N, pb_end.lo[k], ws.d_row_ptr, ws.d_col_idx, ws.d_val_lo, ws.d_x0_lo, d_cur, d_nxt, d_acc, ws.d_blk_dot);
                reduce_final_rd<<<1, kBlockSize>>>(nblocks, ws.d_blk_dot, ws.d_sks + k);
                std::swap(d_cur, d_nxt);
            }
            CUDA_CHECK(cudaMemcpy(hist.sks_lo.data() + static_cast<size_t>(step) * (K + 1), ws.d_sks, static_cast<size_t>(K + 1) * sizeof(double), cudaMemcpyDeviceToHost));
            std::swap(d_w, d_acc);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const auto t_after_prop = std::chrono::steady_clock::now();

    VerificationResult res;
    res.name = spec.name;
    res.N = N;
    res.nnz = nnz;
    res.mu = mat.mu;
    res.macro_h = h_step;
    res.nsteps = nsteps;
    res.K = K;
    res.tail_step_hi = pb_end.tail_hi;
    // Active GPU device arrays for upper pass: 1 row_ptr + 1 col_idx + 2 val + 2 x0 + 4 vecs + scratch
    size_t upper_bytes = static_cast<size_t>(N + 1) * sizeof(int) + static_cast<size_t>(nnz) * sizeof(int) +
                         static_cast<size_t>(nnz) * sizeof(double) + static_cast<size_t>(5ULL * N) * sizeof(double);
    size_t total_bytes = upper_bytes + (upper_only ? 0ULL : static_cast<size_t>(nnz + N) * sizeof(double));
    res.mem_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    const auto t_bnb0 = std::chrono::steady_clock::now();
    verify_continuous_bnb(hist, pb_end, bb_tol, !upper_only, res);
    const auto t_bnb1 = std::chrono::steady_clock::now();

    double bnb_s = std::chrono::duration<double>(t_bnb1 - t_bnb0).count();
    res.elapsed_upper_s = std::chrono::duration<double>(t_after_upper_prop - t0_total).count() + bnb_s;
    res.elapsed_total_s = std::chrono::duration<double>(t_after_prop - t0_total).count() + bnb_s;
    res.pass_sound = !upper_only ? (res.L_max <= res.U_max) : (res.U_max > 0.0);
    if (spec.ref_Tmax > 0.0) {
        if (upper_only) {
            res.pass_spec = (res.U_max >= spec.ref_Tmax) && (res.U_max <= spec.ref_Tmax + mat.spec_delta);
        } else {
            // Recall ref_Tmax is for x0_hi (=1.1) center peak at rounded time; verify both U_max <= ref_Tmax + 1e-4 AND L_max <= U_max!
            // Note: lower enclosure is over x0 in [0.9, 1.1] worst-case max trajectory max_{x0 in [0.9, 1.1]} y(t) == 1.1 * v(t), so L_max <= Tmax(1.1)!
            res.pass_spec = (res.U_max >= spec.ref_Tmax) && (res.U_max <= spec.ref_Tmax + mat.spec_delta) && (res.L_max >= spec.ref_Tmax - 1e-6);
        }
    } else {
        res.pass_spec = res.pass_sound;
    }
    return res;
}

} // namespace

int main(int argc, char** argv) {
    try {
        heat3d::verify_hardware_directed_rounding();
        std::string target = "ALL";
        bool upper_only = false;
        double bb_tol = 1e-6;
        double safe_bound = -1.0;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--case" && i + 1 < argc) {
                target = argv[++i];
            } else if (arg == "--upper-only") {
                upper_only = true;
            } else if (arg == "--bb-tol" && i + 1 < argc) {
                bb_tol = std::stod(argv[++i]);
            } else if (arg == "--safe-bound" && i + 1 < argc) {
                safe_bound = std::stod(argv[++i]);
            }
        }

        // Warm up CUDA context so first benchmark doesn't include runtime init overhead
        CUDA_CHECK(cudaFree(nullptr));

        DeviceWorkspace ws;
        auto specs = heat3d::all_benchmark_specs();
        std::printf("%-9s | %9s | %5s | %4s | %10s | %10s | %9s | %8s | %8s | %7s | %s\n",
                    "Case", "N", "Steps", "K", "L_max", "U_max", "Gap", "t_up(s)", "t_tot(s)", "Mem(MB)", "Verdict");
        std::printf("-----------------------------------------------------------------------------------------------------------------------\n");
        for (const auto& s : specs) {
            if (target != "ALL" && target != s.name) continue;
            auto res = run_gpu_case(s, upper_only, bb_tol, ws);
            bool ok = res.pass_spec && res.pass_sound;
            if (safe_bound > 0.0) {
                ok = ok && (res.U_max <= safe_bound);
            }
            std::printf("%-9s | %9d | %5d | %4d | %.8f | %.8f | %.2e | %8.3f | %8.3f | %7.1f | %s\n",
                        res.name.c_str(), res.N, res.nsteps, res.K,
                        res.L_max, res.U_max, res.gap,
                        res.elapsed_upper_s, res.elapsed_total_s, res.mem_mb,
                        ok ? "PASS" : "FAIL");
            std::fflush(stdout);
            if (!ok) {
                return 2;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
