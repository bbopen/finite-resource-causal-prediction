"""Zero-Sync M=1 Certified INT8 lm_head CUDA Kernel & Blackwell Spark N1X Benchmarks.

Implements a custom CUDA C++ inference extension (compiled via torch.utils.cpp_extension.load_inline
for Blackwell sm_120/sm_121 without --use_fast_math) with two custom kernels:
  1. Peak-bandwidth BF16 GEMV + fused 64-bit ordered atomicMax argmax (`bf16_gemv_argmax`)
  2. Zero-sync 3-stage Lossless Certified INT8 lm_head pipeline (`certified_int8_lm_head`):
       - Stage 0 (1 CTA): convert h_bf16 -> h_f32_buf, compute exact ||h||_2, reset meta_buf
       - Stage 1 (int8_gemv_bounds): coalesced uint4 row-major INT8 GEMV caching h in smem,
         computing s_hat = scale * (W_q . h), U_v = s_hat + ||h||*r_v, L_v = s_hat - ||h||*r_v,
         storing U_buf[v] and atomicMax(L_best) using an exact float->ordered_int32 bijection
       - Stage 2 (filter_survivors): vectorized float4 scan of U_buf >= L_best into cand_ids
       - Stage 3 (exact_bf16_verify_argmax): 1-CTA 8-warp exact FP32 dot product on cand_ids
         over W_bf16 rows, writing the 100%-lossless winning vocab ID into meta_buf[3]

Benchmarks across four vocab/hidden shapes on RTX Spark N1X:
  - Qwen3-Reranker-0.6B (151669 x 1024, real weights + 64 real decode hidden states)
  - Qwen3-Embedding-4B  (151665 x 2560, real weights + 64 real decode hidden states)
  - Inkling-2-Mini      (200058 x 2304, real unpadded unembed + 32 real decode hidden states)
  - Gemma3-27B shape    (262144 x 5376, synthetic weights + aligned-margin & Gaussian states)

Run with:
  python3 -u research/spark_int8_lm_head_kernel.py
"""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.cpp_extension import load_inline
from transformers import AutoTokenizer, Qwen3ForCausalLM, Qwen3Model

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "research"))
import spark_kv_litmus as base_lit  # noqa: E402
import spark_llm_speedups_litmus as prev_lit  # noqa: E402

OUT_JSON = REPO_ROOT / "research" / "spark_int8_lm_head_results.json"
SCRATCH_DIR = Path(
    os.environ.get(
        "SPARK_SCRATCH_DIR",
        str(REPO_ROOT / ".scratch" / "spark_int8_lm_head"),
    )
)
CUDA_BUILD_DIR = SCRATCH_DIR / "cuda_build"
INKLING_PROBE = SCRATCH_DIR / "inkling2_lm_head_probe.pt"
INKLING_CKPT = Path(
    os.environ.get(
        "INKLING_CKPT",
        str(REPO_ROOT / "models" / "Inkling-2-Mini" / "model-00001-of-00001.safetensors"),
    )
)

DEVICE = "cuda"
MAX_CAND = 8192

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <climits>
#include <cmath>

__device__ __forceinline__ int32_t float_to_ordered_int(float val) {
    if (val == 0.0f) val = 0.0f;
    int32_t bits = __float_as_int(val);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int32_t ord) {
    return __int_as_float((ord >= 0) ? ord : (ord ^ 0x7FFFFFFF));
}

__device__ __forceinline__ uint64_t pack_score_row_max(float score, int32_t row) {
    uint32_t ord_u = static_cast<uint32_t>(float_to_ordered_int(score)) ^ 0x80000000u;
    uint32_t row_inv = 0xFFFFFFFFu - static_cast<uint32_t>(row);
    return (static_cast<uint64_t>(ord_u) << 32) | static_cast<uint64_t>(row_inv);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Stage 0: Convert h_bf16 -> h_f32_buf, compute exact ||h||_2, reset meta_buf
// meta_buf layout: [0]=L_best_ord, [1]=cand_count, [2]=overflow, [3]=out_tok_id
// argmax64 layout (optional 1-element uint64_t): reset to 0ULL
__global__ void prepare_h_and_reset_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    float* __restrict__ h_f32_buf,
    float* __restrict__ h_norm_buf,
    int32_t* __restrict__ meta_buf,
    unsigned long long* __restrict__ bf16_argmax64,
    int D
) {
    __shared__ float warp_sq[8];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    float local_sq = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float val = __bfloat162float(h_bf16[j]);
        h_f32_buf[j] = val;
        local_sq = fmaf(val, val, local_sq);
    }
    float w_sum = warp_reduce_sum(local_sq);
    if (lane_id == 0) {
        warp_sq[warp_id] = w_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot_sq += warp_sq[w];
        }
        h_norm_buf[0] = sqrtf(tot_sq);
        meta_buf[0] = INT_MIN;
        meta_buf[1] = 0;
        meta_buf[2] = 0;
        if (bf16_argmax64 != nullptr) {
            bf16_argmax64[0] = 0ULL;
        }
    }
}

__device__ __forceinline__ float dot_i8x4_f4(uint32_t packed, float4 hv, float acc) {
    int32_t b0 = static_cast<int8_t>(packed & 0xFFu);
    int32_t b1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
    int32_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
    int32_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
    acc = fmaf(static_cast<float>(b0), hv.x, acc);
    acc = fmaf(static_cast<float>(b1), hv.y, acc);
    acc = fmaf(static_cast<float>(b2), hv.z, acc);
    acc = fmaf(static_cast<float>(b3), hv.w, acc);
    return acc;
}

template <int ROWS_PER_WARP, bool USE_LDCS>
__global__ void int8_gemv_bounds_kernel(
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scale,
    const float* __restrict__ radius,
    const float* __restrict__ h_f32_buf,
    const float* __restrict__ h_norm_buf,
    float* __restrict__ U_buf,
    float* __restrict__ S_hat_buf,
    int32_t* __restrict__ meta_buf,
    int V,
    int D
) {
    extern __shared__ float smem[];
    int D4 = D >> 2;
    int D16 = D >> 4;
    float* s_h = smem;                   // [D16 * 20] bank-conflict-free padded
    float* s_warp_lmax = smem + D16 * 20;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    const float4* h4_ptr = reinterpret_cast<const float4*>(h_f32_buf);
    float4* sh4_ptr = reinterpret_cast<float4*>(s_h);
    for (int i = tid; i < D4; i += blockDim.x) {
        sh4_ptr[(i >> 2) * 5 + (i & 3)] = h4_ptr[i];
    }
    __syncthreads();

    float h_norm = h_norm_buf[0];
    int base_row = (blockIdx.x * 8 + warp_id) * ROWS_PER_WARP;

    float acc0[ROWS_PER_WARP];
    float acc1[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    const float4* sh_vec = reinterpret_cast<const float4*>(s_h);
    if (base_row + ROWS_PER_WARP <= V) {
        for (int cb = lane_id; cb < D16; cb += 32) {
            uint4 wp[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = base_row + r;
                const uint4* w_ptr = reinterpret_cast<const uint4*>(
                    W_q + static_cast<size_t>(row) * D + (cb << 4)
                );
                if constexpr (USE_LDCS) {
                    wp[r] = __ldcs(w_ptr);
                } else {
                    wp[r] = *w_ptr;
                }
            }
            float4 h0 = sh_vec[cb * 5 + 0];
            float4 h1 = sh_vec[cb * 5 + 1];
            float4 h2 = sh_vec[cb * 5 + 2];
            float4 h3 = sh_vec[cb * 5 + 3];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc0[r] = dot_i8x4_f4(wp[r].x, h0, acc0[r]);
                acc1[r] = dot_i8x4_f4(wp[r].y, h1, acc1[r]);
                acc0[r] = dot_i8x4_f4(wp[r].z, h2, acc0[r]);
                acc1[r] = dot_i8x4_f4(wp[r].w, h3, acc1[r]);
            }
        }
    } else if (base_row < V) {
        for (int cb = lane_id; cb < D16; cb += 32) {
            uint4 wp[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = base_row + r;
                if (row < V) {
                    const uint4* w_ptr = reinterpret_cast<const uint4*>(
                        W_q + static_cast<size_t>(row) * D + (cb << 4)
                    );
                    if constexpr (USE_LDCS) {
                        wp[r] = __ldcs(w_ptr);
                    } else {
                        wp[r] = *w_ptr;
                    }
                }
            }
            float4 h0 = sh_vec[cb * 5 + 0];
            float4 h1 = sh_vec[cb * 5 + 1];
            float4 h2 = sh_vec[cb * 5 + 2];
            float4 h3 = sh_vec[cb * 5 + 3];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (base_row + r < V) {
                    acc0[r] = dot_i8x4_f4(wp[r].x, h0, acc0[r]);
                    acc1[r] = dot_i8x4_f4(wp[r].y, h1, acc1[r]);
                    acc0[r] = dot_i8x4_f4(wp[r].z, h2, acc0[r]);
                    acc1[r] = dot_i8x4_f4(wp[r].w, h3, acc1[r]);
                }
            }
        }
    }

    float my_row_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float red = warp_reduce_sum(acc0[r] + acc1[r]);
        if (lane_id == r) {
            my_row_sum = red;
        }
    }

    float my_l = -INFINITY;
    if (lane_id < ROWS_PER_WARP) {
        int row = base_row + lane_id;
        if (row < V) {
            float sc = scale[row];
            float rad = radius[row];
            float s_hat = my_row_sum * sc;
            float delta = h_norm * rad;
            float u_val = s_hat + delta;
            float l_val = s_hat - delta;
            U_buf[row] = u_val;
            if (S_hat_buf != nullptr) {
                S_hat_buf[row] = s_hat;
            }
            my_l = l_val;
        }
    }

    float warp_lmax = warp_reduce_max(my_l);
    if (lane_id == 0) {
        s_warp_lmax[warp_id] = warp_lmax;
    }
    __syncthreads();

    if (tid == 0) {
        float cta_lmax = s_warp_lmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            cta_lmax = fmaxf(cta_lmax, s_warp_lmax[w]);
        }
        if (cta_lmax > -INFINITY) {
            atomicMax(&meta_buf[0], float_to_ordered_int(cta_lmax));
        }
    }
}

__global__ void filter_survivors_kernel(
    const float* __restrict__ U_buf,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ meta_buf,
    int V,
    int max_cand
) {
    float L_best = ordered_int_to_float(meta_buf[0]);
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;

    if (idx + 3 < V) {
        float4 u4 = reinterpret_cast<const float4*>(U_buf)[idx >> 2];
        float vals[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (vals[k] >= L_best) {
                int pos = atomicAdd(&meta_buf[1], 1);
                if (pos < max_cand) {
                    cand_ids[pos] = idx + k;
                } else {
                    atomicExch(&meta_buf[2], 1);
                }
            }
        }
    } else {
        for (int v = idx; v < V && v < idx + 4; ++v) {
            if (U_buf[v] >= L_best) {
                int pos = atomicAdd(&meta_buf[1], 1);
                if (pos < max_cand) {
                    cand_ids[pos] = v;
                } else {
                    atomicExch(&meta_buf[2], 1);
                }
            }
        }
    }
}

__global__ void exact_bf16_verify_argmax_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const float* __restrict__ h_f32_buf,
    const int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ meta_buf,
    int D,
    int max_cand
) {
    extern __shared__ float smem[];
    float* s_h = smem;  // [D]
    __shared__ float warp_best_val[8];
    __shared__ int32_t warp_best_id[8];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    int D4 = D >> 2;
    const float4* h4_ptr = reinterpret_cast<const float4*>(h_f32_buf);
    float4* sh4_ptr = reinterpret_cast<float4*>(s_h);
    for (int i = tid; i < D4; i += blockDim.x) {
        sh4_ptr[i] = h4_ptr[i];
    }
    __syncthreads();

    int raw_cnt = meta_buf[1];
    int n_cand = (raw_cnt < max_cand) ? raw_cnt : max_cand;
    int D8 = D >> 3;
    const float4* sh_vec = reinterpret_cast<const float4*>(s_h);

    float best_val = -INFINITY;
    int32_t best_id = 0;

    for (int c_idx = warp_id; c_idx < n_cand; c_idx += 8) {
        int32_t row = cand_ids[c_idx];
        float acc = 0.0f;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(row) * D);
        for (int cb = lane_id; cb < D8; cb += 32) {
            uint4 w_pack = w_ptr[cb];
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w_pack);
            float4 h0 = sh_vec[cb * 2 + 0];
            float4 h1 = sh_vec[cb * 2 + 1];
            acc = fmaf(__bfloat162float(wb[0]), h0.x, acc);
            acc = fmaf(__bfloat162float(wb[1]), h0.y, acc);
            acc = fmaf(__bfloat162float(wb[2]), h0.z, acc);
            acc = fmaf(__bfloat162float(wb[3]), h0.w, acc);
            acc = fmaf(__bfloat162float(wb[4]), h1.x, acc);
            acc = fmaf(__bfloat162float(wb[5]), h1.y, acc);
            acc = fmaf(__bfloat162float(wb[6]), h1.z, acc);
            acc = fmaf(__bfloat162float(wb[7]), h1.w, acc);
        }
        float dot = warp_reduce_sum(acc);
        if (lane_id == 0) {
            if (dot > best_val || (dot == best_val && row < best_id)) {
                best_val = dot;
                best_id = row;
            }
        }
    }

    if (lane_id == 0) {
        warp_best_val[warp_id] = best_val;
        warp_best_id[warp_id] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float g_val = warp_best_val[0];
        int32_t g_id = warp_best_id[0];
        for (int w = 1; w < 8; ++w) {
            float v = warp_best_val[w];
            int32_t id = warp_best_id[w];
            if (v > g_val || (v == g_val && id < g_id)) {
                g_val = v;
                g_id = id;
            }
        }
        meta_buf[3] = g_id;
    }
}

template <int ROWS_PER_WARP, bool USE_LDCS>
__global__ void bf16_gemv_argmax_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const float* __restrict__ h_f32_buf,
    unsigned long long* __restrict__ argmax64,
    int32_t* __restrict__ meta_buf,
    int V,
    int D
) {
    extern __shared__ float smem[];
    float* s_h = smem;  // [D]
    __shared__ uint64_t warp_best[8];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    int D4 = D >> 2;
    const float4* h4_ptr = reinterpret_cast<const float4*>(h_f32_buf);
    float4* sh4_ptr = reinterpret_cast<float4*>(s_h);
    for (int i = tid; i < D4; i += blockDim.x) {
        sh4_ptr[i] = h4_ptr[i];
    }
    __syncthreads();

    int base_row = (blockIdx.x * 8 + warp_id) * ROWS_PER_WARP;
    int D8 = D >> 3;
    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc[r] = 0.0f;
    }

    const float4* sh_vec = reinterpret_cast<const float4*>(s_h);
    for (int cb = lane_id; cb < D8; cb += 32) {
        float4 h0 = sh_vec[cb * 2 + 0];
        float4 h1 = sh_vec[cb * 2 + 1];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_row + r;
            if (row < V) {
                const uint4* w_ptr = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(row) * D + (cb << 3));
                uint4 wp = USE_LDCS ? __ldcs(w_ptr) : *w_ptr;
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wp);
                float a = acc[r];
                a = fmaf(__bfloat162float(wb[0]), h0.x, a);
                a = fmaf(__bfloat162float(wb[1]), h0.y, a);
                a = fmaf(__bfloat162float(wb[2]), h0.z, a);
                a = fmaf(__bfloat162float(wb[3]), h0.w, a);
                a = fmaf(__bfloat162float(wb[4]), h1.x, a);
                a = fmaf(__bfloat162float(wb[5]), h1.y, a);
                a = fmaf(__bfloat162float(wb[6]), h1.z, a);
                a = fmaf(__bfloat162float(wb[7]), h1.w, a);
                acc[r] = a;
            }
        }
    }

    float my_score = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float red = warp_reduce_sum(acc[r]);
        if (lane_id == r) {
            my_score = red;
        }
    }

    uint64_t my_pack = 0ULL;
    if (lane_id < ROWS_PER_WARP) {
        int row = base_row + lane_id;
        if (row < V) {
            my_pack = pack_score_row_max(my_score, row);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, my_pack, offset);
        if (other > my_pack) my_pack = other;
    }
    if (lane_id == 0) {
        warp_best[warp_id] = my_pack;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t cta_pack = warp_best[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (warp_best[w] > cta_pack) cta_pack = warp_best[w];
        }
        unsigned long long prev = atomicMax(argmax64, static_cast<unsigned long long>(cta_pack));
        if (cta_pack > prev) {
            uint32_t row_inv = static_cast<uint32_t>(cta_pack & 0xFFFFFFFFULL);
            meta_buf[3] = static_cast<int32_t>(0xFFFFFFFFu - row_inv);
        }
    }
}

__global__ void bf16_finish_argmax_kernel(
    const unsigned long long* __restrict__ argmax64,
    int32_t* __restrict__ meta_buf
) {
    uint64_t best = static_cast<uint64_t>(argmax64[0]);
    uint32_t row_inv = static_cast<uint32_t>(best & 0xFFFFFFFFULL);
    meta_buf[3] = static_cast<int32_t>(0xFFFFFFFFu - row_inv);
}

__global__ void test_ordered_bijection_kernel(
    const float* __restrict__ in_vals,
    int32_t* __restrict__ out_ord,
    float* __restrict__ out_rt,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int32_t o = float_to_ordered_int(in_vals[i]);
        out_ord[i] = o;
        out_rt[i] = ordered_int_to_float(o);
    }
}

void run_int8_scan_only(
    torch::Tensor h_bf16,
    torch::Tensor W_q,
    torch::Tensor scale,
    torch::Tensor radius,
    torch::Tensor h_f32_buf,
    torch::Tensor h_norm_buf,
    torch::Tensor U_buf,
    torch::Tensor S_hat_buf,
    torch::Tensor meta_buf,
    int rows_per_warp,
    bool use_ldcs,
    bool write_s_hat
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int V = W_q.size(0);
    int D = W_q.size(1);

    prepare_h_and_reset_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_bf16.data_ptr<at::BFloat16>()),
        h_f32_buf.data_ptr<float>(),
        h_norm_buf.data_ptr<float>(),
        meta_buf.data_ptr<int32_t>(),
        nullptr,
        D
    );

    int rows_per_cta = 8 * rows_per_warp;
    int grid = (V + rows_per_cta - 1) / rows_per_cta;
    size_t smem_bytes = static_cast<size_t>((D >> 4) * 20 + 8) * sizeof(float);
    float* s_hat_ptr = write_s_hat ? S_hat_buf.data_ptr<float>() : nullptr;

    if (rows_per_warp == 2 && !use_ldcs) {
        int8_gemv_bounds_kernel<2, false><<<grid, 256, smem_bytes, stream>>>(
            W_q.data_ptr<int8_t>(), scale.data_ptr<float>(), radius.data_ptr<float>(),
            h_f32_buf.data_ptr<float>(), h_norm_buf.data_ptr<float>(),
            U_buf.data_ptr<float>(), s_hat_ptr, meta_buf.data_ptr<int32_t>(), V, D);
    } else if (rows_per_warp == 2 && use_ldcs) {
        int8_gemv_bounds_kernel<2, true><<<grid, 256, smem_bytes, stream>>>(
            W_q.data_ptr<int8_t>(), scale.data_ptr<float>(), radius.data_ptr<float>(),
            h_f32_buf.data_ptr<float>(), h_norm_buf.data_ptr<float>(),
            U_buf.data_ptr<float>(), s_hat_ptr, meta_buf.data_ptr<int32_t>(), V, D);
    } else if (rows_per_warp == 4 && !use_ldcs) {
        int8_gemv_bounds_kernel<4, false><<<grid, 256, smem_bytes, stream>>>(
            W_q.data_ptr<int8_t>(), scale.data_ptr<float>(), radius.data_ptr<float>(),
            h_f32_buf.data_ptr<float>(), h_norm_buf.data_ptr<float>(),
            U_buf.data_ptr<float>(), s_hat_ptr, meta_buf.data_ptr<int32_t>(), V, D);
    } else {
        int8_gemv_bounds_kernel<4, true><<<grid, 256, smem_bytes, stream>>>(
            W_q.data_ptr<int8_t>(), scale.data_ptr<float>(), radius.data_ptr<float>(),
            h_f32_buf.data_ptr<float>(), h_norm_buf.data_ptr<float>(),
            U_buf.data_ptr<float>(), s_hat_ptr, meta_buf.data_ptr<int32_t>(), V, D);
    }
}

void run_certified_int8_lm_head(
    torch::Tensor h_bf16,
    torch::Tensor W_bf16,
    torch::Tensor W_q,
    torch::Tensor scale,
    torch::Tensor radius,
    torch::Tensor h_f32_buf,
    torch::Tensor h_norm_buf,
    torch::Tensor U_buf,
    torch::Tensor S_hat_buf,
    torch::Tensor cand_ids,
    torch::Tensor meta_buf,
    int rows_per_warp,
    bool use_ldcs,
    bool write_s_hat
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int V = W_q.size(0);
    int D = W_q.size(1);
    int max_cand = cand_ids.size(0);

    run_int8_scan_only(
        h_bf16, W_q, scale, radius, h_f32_buf, h_norm_buf,
        U_buf, S_hat_buf, meta_buf, rows_per_warp, use_ldcs, write_s_hat
    );

    int f_grid = ((V + 3) / 4 + 255) / 256;
    filter_survivors_kernel<<<f_grid, 256, 0, stream>>>(
        U_buf.data_ptr<float>(),
        cand_ids.data_ptr<int32_t>(),
        meta_buf.data_ptr<int32_t>(),
        V,
        max_cand
    );

    size_t v_smem = static_cast<size_t>(D) * sizeof(float);
    exact_bf16_verify_argmax_kernel<<<1, 256, v_smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
        h_f32_buf.data_ptr<float>(),
        cand_ids.data_ptr<int32_t>(),
        meta_buf.data_ptr<int32_t>(),
        D,
        max_cand
    );
}

void run_bf16_gemv_argmax(
    torch::Tensor h_bf16,
    torch::Tensor W_bf16,
    torch::Tensor h_f32_buf,
    torch::Tensor h_norm_buf,
    torch::Tensor meta_buf,
    torch::Tensor argmax64,
    int rows_per_warp,
    bool use_ldcs
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int V = W_bf16.size(0);
    int D = W_bf16.size(1);

    prepare_h_and_reset_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_bf16.data_ptr<at::BFloat16>()),
        h_f32_buf.data_ptr<float>(),
        h_norm_buf.data_ptr<float>(),
        meta_buf.data_ptr<int32_t>(),
        reinterpret_cast<unsigned long long*>(argmax64.data_ptr<int64_t>()),
        D
    );

    int rows_per_cta = 8 * rows_per_warp;
    int grid = (V + rows_per_cta - 1) / rows_per_cta;
    size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);

    if (rows_per_warp == 2 && !use_ldcs) {
        bf16_gemv_argmax_kernel<2, false><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
            h_f32_buf.data_ptr<float>(),
            reinterpret_cast<unsigned long long*>(argmax64.data_ptr<int64_t>()),
            meta_buf.data_ptr<int32_t>(), V, D);
    } else if (rows_per_warp == 2 && use_ldcs) {
        bf16_gemv_argmax_kernel<2, true><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
            h_f32_buf.data_ptr<float>(),
            reinterpret_cast<unsigned long long*>(argmax64.data_ptr<int64_t>()),
            meta_buf.data_ptr<int32_t>(), V, D);
    } else if (rows_per_warp == 4 && !use_ldcs) {
        bf16_gemv_argmax_kernel<4, false><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
            h_f32_buf.data_ptr<float>(),
            reinterpret_cast<unsigned long long*>(argmax64.data_ptr<int64_t>()),
            meta_buf.data_ptr<int32_t>(), V, D);
    } else {
        bf16_gemv_argmax_kernel<4, true><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
            h_f32_buf.data_ptr<float>(),
            reinterpret_cast<unsigned long long*>(argmax64.data_ptr<int64_t>()),
            meta_buf.data_ptr<int32_t>(), V, D);
    }

    bf16_finish_argmax_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const unsigned long long*>(argmax64.data_ptr<int64_t>()),
        meta_buf.data_ptr<int32_t>()
    );
}

std::tuple<torch::Tensor, torch::Tensor> test_ordered_bijection(torch::Tensor vals) {
    int N = vals.numel();
    auto ord = torch::empty({N}, torch::dtype(torch::kInt32).device(vals.device()));
    auto rt = torch::empty({N}, torch::dtype(torch::kFloat32).device(vals.device()));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    test_ordered_bijection_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        vals.data_ptr<float>(), ord.data_ptr<int32_t>(), rt.data_ptr<float>(), N);
    return {ord, rt};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_int8_scan_only", &run_int8_scan_only, "INT8 bounds GEMV Stage 0+1");
    m.def("run_certified_int8_lm_head", &run_certified_int8_lm_head, "Certified INT8 3-stage lm_head");
    m.def("run_bf16_gemv_argmax", &run_bf16_gemv_argmax, "BF16 GEMV + ordered argmax");
    m.def("test_ordered_bijection", &test_ordered_bijection, "Test float<->ordered_int bijection");
}
"""


def compile_extension():
    CUDA_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ext = load_inline(
        name="spark_int8_lm_head_ext_v2",
        cpp_sources="",
        cuda_sources=CUDA_SRC,
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
        build_directory=str(CUDA_BUILD_DIR),
        verbose=False,
    )
    print(f"[CUDA Compile] Built spark_int8_lm_head_ext_v2 in {time.perf_counter() - t0:.2f}s")
    return ext


def measure_stream_512mib() -> tuple[float, float]:
    """Measure live 512 MiB BF16 STREAM read bandwidth via buf.sum()."""
    n_elems = 256 * 1024 * 1024  # 512 MiB BF16 = 536,870,912 bytes
    buf = torch.ones(n_elems, dtype=torch.bfloat16, device=DEVICE)
    for _ in range(5):
        _ = buf.sum()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    for i in range(15):
        st[i].record()
        _ = buf.sum()
        en[i].record()
    torch.cuda.synchronize()
    ts_ms = sorted(s.elapsed_time(e) for s, e in zip(st, en))
    med_ms = ts_ms[len(ts_ms) // 2]
    stream_gb_s = (n_elems * 2 / 1e9) / (med_ms * 1e-3)
    del buf
    torch.cuda.empty_cache()
    return round(med_ms, 3), round(stream_gb_s, 2)


def measure_live_hardware() -> dict:
    """Measure live 512 MiB BF16 STREAM read bandwidth and GPU telemetry from nvidia-smi."""
    med_ms, stream_gb_s = measure_stream_512mib()

    telem = {
        "stream_512mib_ms": med_ms,
        "stream_512mib_gb_s": stream_gb_s,
        "sm_clock_mhz": None,
        "graphics_clock_mhz": None,
        "power_draw_w": None,
        "temperature_gpu_c": None,
        "pstate": None,
        "clocks_event_reasons_active": None,
    }
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.gr,clocks.sm,power.draw,temperature.gpu,pstate,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        if raw:
            parts = [p.strip() for p in raw.splitlines()[0].split(",")]
            if len(parts) >= 6:
                telem["graphics_clock_mhz"] = float(parts[0].replace("MHz", "").strip())
                telem["sm_clock_mhz"] = float(parts[1].replace("MHz", "").strip())
                telem["power_draw_w"] = float(parts[2].replace("W", "").strip())
                telem["temperature_gpu_c"] = float(parts[3])
                telem["pstate"] = parts[4]
                telem["clocks_event_reasons_active"] = parts[5]
    except Exception as exc:
        telem["nvidia_smi_error"] = str(exc)

    print(
        f"[Live Hardware] STREAM 512MiB={telem['stream_512mib_ms']:.3f} ms "
        f"({telem['stream_512mib_gb_s']:.2f} GB/s) | "
        f"SM={telem['sm_clock_mhz']} MHz | Pwr={telem['power_draw_w']} W | "
        f"Temp={telem['temperature_gpu_c']} C | PState={telem['pstate']} | "
        f"ClkReason={telem['clocks_event_reasons_active']}"
    )
    return telem


def quantize_int8_symmetric(W_bf16: torch.Tensor):
    """Symmetric row-wise INT8 + exact outward row residual radius matching kernel math."""
    V, D = W_bf16.shape
    assert D % 16 == 0, f"D={D} must be multiple of 16"
    Wf = W_bf16.float()
    w_norms = torch.linalg.vector_norm(Wf, dim=-1)
    abs_max = Wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (abs_max / 127.0).squeeze(-1).contiguous()
    W_q = torch.round(Wf / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    W_hat = W_q.float() * scale[:, None]
    r_row = (torch.linalg.vector_norm(Wf - W_hat, dim=-1) * (1.0 + 1e-4) + 1e-4 + 1e-5 * w_norms).contiguous()
    return W_q, scale, r_row, W_hat


def make_workspace(V: int, D: int):
    return {
        "h_f32_buf": torch.empty((D,), dtype=torch.float32, device=DEVICE),
        "h_norm_buf": torch.empty((1,), dtype=torch.float32, device=DEVICE),
        "U_buf": torch.empty((V,), dtype=torch.float32, device=DEVICE),
        "S_hat_buf": torch.empty((V,), dtype=torch.float32, device=DEVICE),
        "cand_ids": torch.empty((MAX_CAND,), dtype=torch.int32, device=DEVICE),
        "meta_buf": torch.empty((4,), dtype=torch.int32, device=DEVICE),
        "argmax64": torch.empty((1,), dtype=torch.int64, device=DEVICE),
    }


def time_cuda(fn, warm: int = 30, iters: int = 150) -> tuple[float, float]:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))  # us
    return round(ts[len(ts) // 2], 1), round(ts[int(0.95 * (len(ts) - 1))], 1)


def time_cuda_interleaved(fns: dict, warm: int, iters: int) -> dict:
    """Interleave kernels per iteration so concurrent DVFS/bandwidth drift affects all equally."""
    for fn in fns.values():
        for _ in range(warm):
            fn()
    torch.cuda.synchronize()
    st = {k: [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for k in fns}
    en = {k: [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for k in fns}
    for i in range(iters):
        for k, fn in fns.items():
            st[k][i].record()
            fn()
            en[k][i].record()
    torch.cuda.synchronize()
    out = {}
    for k in fns:
        raw_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(st[k], en[k])]
        sorted_us = sorted(raw_us)
        out[k] = {
            "med": round(sorted_us[iters // 2], 1),
            "p95": round(sorted_us[int(0.95 * (iters - 1))], 1),
            "samples": raw_us,
        }
    return out


def run_unit_tests(ext):
    print("[Unit Tests] Verifying float_to_ordered_int bijection...")
    test_vals = torch.tensor(
        [-1e30, -500.25, -1.0, -1e-6, -0.0, 0.0, 1e-6, 1.0, 500.25, 1e30],
        dtype=torch.float32,
        device=DEVICE,
    )
    ord_i, rt_f = ext.test_ordered_bijection(test_vals)
    ord_list = ord_i.cpu().tolist()
    rt_list = rt_f.cpu().tolist()
    assert ord_list == sorted(ord_list), f"Order violated: {ord_list}"
    # Strictly increasing except -0.0 == 0.0
    for i in range(len(ord_list) - 1):
        if test_vals[i].item() == 0.0 and test_vals[i + 1].item() == 0.0:
            assert ord_list[i] == ord_list[i + 1] == 0
        else:
            assert ord_list[i] < ord_list[i + 1], f"Strict order violated at {i}: {ord_list[i]} vs {ord_list[i+1]}"
    assert all(math.isclose(a, b, rel_tol=0, abs_tol=0) for a, b in zip(test_vals.cpu().tolist(), rt_list))

    print("[Unit Tests] Verifying all-negative & mixed logits exact GEMV + argmax + CUDA Graph...")
    V_t, D_t = 4099, 2304  # non-multiple of 32 for V, multiple of 16 for D
    W_t = torch.randn(V_t, D_t, dtype=torch.bfloat16, device=DEVICE) * 0.02
    W_q, sc, rad, W_hat = quantize_int8_symmetric(W_t)
    ws = make_workspace(V_t, D_t)

    for bias_mode in ["mixed", "all_negative"]:
        h_t = torch.randn(1, D_t, dtype=torch.bfloat16, device=DEVICE)
        if bias_mode == "all_negative":
            # Force every row dot product strongly negative by making W negative mean relative to h
            h_pos = h_t.abs() + 0.5
            W_neg = -(W_t.abs() + 0.05)
            W_use = W_neg
            h_use = h_pos
            W_q_u, sc_u, rad_u, W_hat_u = quantize_int8_symmetric(W_use)
        else:
            W_use, h_use = W_t, h_t
            W_q_u, sc_u, rad_u, W_hat_u = W_q, sc, rad, W_hat

        exact_logits = (W_use.float() @ h_use.float().t()).squeeze(-1)
        exact_top1 = int(exact_logits.argmax().item())
        ref_s_hat = (W_hat_u @ h_use.squeeze(0).float())

        for rpw in [2, 4]:
            for ldcs in [False, True]:
                ext.run_certified_int8_lm_head(
                    h_use.squeeze(0), W_use, W_q_u, sc_u, rad_u,
                    ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
                    ws["cand_ids"], ws["meta_buf"], rpw, ldcs, True,
                )
                torch.cuda.synchronize()
                s_hat_diff = float((ws["S_hat_buf"] - ref_s_hat).abs().max().item())
                assert s_hat_diff < 1e-3, f"s_hat diff {s_hat_diff} for {bias_mode}/rpw={rpw}/ldcs={ldcs}"
                overflow = int(ws["meta_buf"][2].item())
                out_tok = int(ws["meta_buf"][3].item())
                assert overflow == 0, "Unexpected overflow"
                assert out_tok == exact_top1, f"{bias_mode} mismatch: got {out_tok}, expected {exact_top1}"

                ext.run_bf16_gemv_argmax(
                    h_use.squeeze(0), W_use, ws["h_f32_buf"], ws["h_norm_buf"],
                    ws["meta_buf"], ws["argmax64"], rpw, ldcs,
                )
                torch.cuda.synchronize()
                bf16_tok = int(ws["meta_buf"][3].item())
                bf16_torch_tok = int(F.linear(h_use, W_use).float().argmax().item())
                assert bf16_tok == bf16_torch_tok or bf16_tok == exact_top1, (
                    f"BF16 kernel mismatch: got {bf16_tok} vs {bf16_torch_tok}/{exact_top1}"
                )

    # CUDA Graph capture & replay check!
    h_buf_graph = h_t.squeeze(0).clone()
    # Warmup stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            ext.run_certified_int8_lm_head(
                h_buf_graph, W_t, W_q, sc, rad,
                ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
                ws["cand_ids"], ws["meta_buf"], 4, True, False,
            )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.run_certified_int8_lm_head(
            h_buf_graph, W_t, W_q, sc, rad,
            ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
            ws["cand_ids"], ws["meta_buf"], 4, True, False,
        )
    # Test two new unseen queries under CUDA Graph replay
    for _ in range(4):
        h_new = torch.randn(D_t, dtype=torch.bfloat16, device=DEVICE)
        h_buf_graph.copy_(h_new)
        g.replay()
        torch.cuda.synchronize()
        got_g = int(ws["meta_buf"][3].item())
        exp_g = int((W_t.float() @ h_new.float()).argmax().item())
        assert got_g == exp_g, f"CUDA Graph replay mismatch: {got_g} vs {exp_g}"
    print("[Unit Tests] ALL PASSED (bijection, all-negative logits, s_hat parity <1e-3, BF16 parity, CUDA Graph replay).")


def audit_and_benchmark_shape(
    ext, label: str, W_bf16: torch.Tensor, H_bf16: torch.Tensor, is_synth: bool
) -> dict:
    V, D = W_bf16.shape
    M = H_bf16.shape[0]
    W_q, scale, radius, _ = quantize_int8_symmetric(W_bf16)
    ws = make_workspace(V, D)

    # Full M-token mathematical & kernel soundness audit
    surv_counts = []
    exact_matches = 0
    overflows = 0
    interval_viols = 0
    exact_bf16_kernel_matches = 0

    h_norms = torch.linalg.vector_norm(H_bf16.float(), dim=-1)
    for t in range(M):
        ht = H_bf16[t]
        exact_logits = (W_bf16.float() @ ht.float())
        exact_top1 = int(exact_logits.argmax().item())

        ext.run_certified_int8_lm_head(
            ht, W_bf16, W_q, scale, radius,
            ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
            ws["cand_ids"], ws["meta_buf"], 4, True, True,
        )
        torch.cuda.synchronize()
        u_vals = ws["U_buf"]
        s_hat = ws["S_hat_buf"]
        l_vals = 2.0 * s_hat - u_vals
        if ((exact_logits < l_vals - 1e-3) | (exact_logits > u_vals + 1e-3)).any():
            interval_viols += 1
        cnt = int(ws["meta_buf"][1].item())
        ov = int(ws["meta_buf"][2].item())
        pred = int(ws["meta_buf"][3].item())
        surv_counts.append(cnt)
        overflows += ov
        if pred == exact_top1:
            exact_matches += 1

        ext.run_bf16_gemv_argmax(
            ht, W_bf16, ws["h_f32_buf"], ws["h_norm_buf"],
            ws["meta_buf"], ws["argmax64"], 4, True,
        )
        torch.cuda.synchronize()
        pred_bf = int(ws["meta_buf"][3].item())
        if pred_bf == exact_top1:
            exact_bf16_kernel_matches += 1

    assert interval_viols == 0, f"{label}: interval violations={interval_viols}"
    assert overflows == 0, f"{label}: cand overflows={overflows}"
    assert exact_matches == M, f"{label}: exact_matches={exact_matches}/{M}"

    s_sorted = sorted(surv_counts)
    med_surv = s_sorted[M // 2]
    p95_surv = s_sorted[int(0.95 * (M - 1))]
    mean_surv = sum(s_sorted) / M

    # Representative benchmark hidden state = median-survivor step
    rep_idx = min(range(M), key=lambda i: abs(surv_counts[i] - med_surv))
    h_rep_2d = H_bf16[rep_idx : rep_idx + 1].contiguous()
    h_rep_1d = H_bf16[rep_idx].contiguous()
    h_rep_norm = float(h_norms[rep_idx].item())

    is_large = (V * D) > 500_000_000
    tune_warm, tune_iters = (4, 12) if is_large else (10, 30)
    bench_warm, bench_iters = (8, 25) if is_large else (20, 80)

    # Also tune (rows_per_warp, use_ldcs) on INT8 & BF16 for best Spark throughput
    best_i8_cfg = (4, True)
    best_i8_us = 1e9
    for rpw in [2, 4]:
        for ldcs in [False, True]:
            m_us, _ = time_cuda(
                lambda r=rpw, l=ldcs: ext.run_certified_int8_lm_head(
                    h_rep_1d, W_bf16, W_q, scale, radius,
                    ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
                    ws["cand_ids"], ws["meta_buf"], r, l, False,
                ),
                warm=tune_warm, iters=tune_iters,
            )
            if m_us < best_i8_us:
                best_i8_us = m_us
                best_i8_cfg = (rpw, ldcs)

    best_bf_cfg = (4, True)
    best_bf_us = 1e9
    for rpw in [2, 4]:
        for ldcs in [False, True]:
            m_us, _ = time_cuda(
                lambda r=rpw, l=ldcs: ext.run_bf16_gemv_argmax(
                    h_rep_1d, W_bf16, ws["h_f32_buf"], ws["h_norm_buf"],
                    ws["meta_buf"], ws["argmax64"], r, l,
                ),
                warm=tune_warm, iters=tune_iters,
            )
            if m_us < best_bf_us:
                best_bf_us = m_us
                best_bf_cfg = (rpw, ldcs)

    rpw_i8, ldcs_i8 = best_i8_cfg
    rpw_bf, ldcs_bf = best_bf_cfg

    # Prepare FP8 _scaled_mm dynamic verified baseline
    V_pad = ((V + 15) // 16) * 16
    W_pad = F.pad(W_bf16, (0, 0, 0, V_pad - V)) if V_pad != V else W_bf16
    Wf_p = W_pad.float()
    sc_b = Wf_p.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
    W_fp8_t = (Wf_p / sc_b).to(torch.float8_e4m3fn).t()
    W_hat_fp8 = W_fp8_t.t().float() * sc_b
    r_fp8 = (torch.linalg.vector_norm(Wf_p - W_hat_fp8, dim=-1)[:V] * (1.0 + 1e-4) + 1e-4).contiguous()
    sc_b_1d = sc_b.squeeze(-1).unsqueeze(0).contiguous()
    h_fp8_16 = h_rep_2d.expand(16, D).to(torch.float8_e4m3fn)
    sc_a_16 = torch.ones((16, 1), dtype=torch.float32, device=DEVICE)
    del W_pad, Wf_p, W_hat_fp8, sc_b

    def fp8_dyn():
        logits_c = torch._scaled_mm(h_fp8_16, W_fp8_t, scale_a=sc_a_16, scale_b=sc_b_1d, out_dtype=torch.bfloat16)[0, :V].float()
        rad_v = h_rep_norm * r_fp8
        l_best = (logits_c - rad_v).max()
        cand_idx = ((logits_c + rad_v) >= l_best).nonzero(as_tuple=True)[0]
        sub_logits = F.linear(h_rep_2d, W_bf16[cand_idx])
        return cand_idx[sub_logits.argmax(dim=-1)]

    fp8_pred = int(fp8_dyn().item())
    fp32_rep_top1 = int((W_bf16.float() @ h_rep_1d.float()).argmax().item())
    bf16_rep_top1 = int(F.linear(h_rep_2d, W_bf16).argmax(dim=-1).item())
    fp8_matches_fp32 = fp8_pred == fp32_rep_top1
    fp8_matches_pt_bf16 = fp8_pred == bf16_rep_top1
    pt_bf16_matches_fp32 = bf16_rep_top1 == fp32_rep_top1
    if not is_synth:
        assert fp8_matches_fp32, f"{label}: fp8_dyn mismatch {fp8_pred} vs {fp32_rep_top1}"

    def run_i8_full():
        ext.run_certified_int8_lm_head(
            h_rep_1d, W_bf16, W_q, scale, radius,
            ws["h_f32_buf"], ws["h_norm_buf"], ws["U_buf"], ws["S_hat_buf"],
            ws["cand_ids"], ws["meta_buf"], rpw_i8, ldcs_i8, False,
        )

    # Capture CUDA Graph before interleaved timing
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            run_i8_full()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_i8_full()

    shape_stream_ms, shape_stream_gb_s = measure_stream_512mib()

    timings = time_cuda_interleaved(
        {
            "pt_bf16": lambda: F.linear(h_rep_2d, W_bf16).argmax(dim=-1),
            "cu_bf16": lambda: ext.run_bf16_gemv_argmax(
                h_rep_1d, W_bf16, ws["h_f32_buf"], ws["h_norm_buf"],
                ws["meta_buf"], ws["argmax64"], rpw_bf, ldcs_bf,
            ),
            "fp8_dyn": fp8_dyn,
            "cu_i8_scan": lambda: ext.run_int8_scan_only(
                h_rep_1d, W_q, scale, radius, ws["h_f32_buf"], ws["h_norm_buf"],
                ws["U_buf"], ws["S_hat_buf"], ws["meta_buf"], rpw_i8, ldcs_i8, False,
            ),
            "cu_i8_full": run_i8_full,
            "cu_i8_graph": lambda: graph.replay(),
        },
        warm=bench_warm,
        iters=bench_iters,
    )
    del graph, W_fp8_t, r_fp8, sc_b_1d, h_fp8_16, sc_a_16

    pt_bf16_med, pt_bf16_p95 = timings["pt_bf16"]["med"], timings["pt_bf16"]["p95"]
    cu_bf16_med, cu_bf16_p95 = timings["cu_bf16"]["med"], timings["cu_bf16"]["p95"]
    fp8_dyn_med, fp8_dyn_p95 = timings["fp8_dyn"]["med"], timings["fp8_dyn"]["p95"]
    cu_i8_scan_med, cu_i8_scan_p95 = timings["cu_i8_scan"]["med"], timings["cu_i8_scan"]["p95"]
    cu_i8_full_med, cu_i8_full_p95 = timings["cu_i8_full"]["med"], timings["cu_i8_full"]["p95"]
    cu_i8_graph_med, cu_i8_graph_p95 = timings["cu_i8_graph"]["med"], timings["cu_i8_graph"]["p95"]

    ovh_diffs = sorted(f - sc for f, sc in zip(timings["cu_i8_full"]["samples"], timings["cu_i8_scan"]["samples"]))
    verify_overhead_us = round(ovh_diffs[len(ovh_diffs) // 2], 1)

    bf16_bytes = V * D * 2
    # Exact INT8 read/write traffic: W_q (V*D) + scale (4V) + radius (4V) + U_buf write+read (8V) + survivor BF16 rows
    i8_bytes = V * D * 1 + V * 16 + surv_counts[rep_idx] * D * 2
    bf16_pt_gbs = (bf16_bytes / 1e9) / (pt_bf16_med / 1e6)
    bf16_cu_gbs = (bf16_bytes / 1e9) / (cu_bf16_med / 1e6)
    i8_full_gbs = (i8_bytes / 1e9) / (cu_i8_full_med / 1e6)
    i8_scan_gbs = ((V * D + V * 12) / 1e9) / (cu_i8_scan_med / 1e6)
    eff_vs_cubf16 = round(100.0 * i8_full_gbs / bf16_cu_gbs, 1) if bf16_cu_gbs > 0 else 0.0

    def pct_stream(gb_s: float) -> float:
        return round(100.0 * gb_s / shape_stream_gb_s, 1) if shape_stream_gb_s > 0 else 0.0

    res = {
        "V": V,
        "D": D,
        "M_tokens": M,
        "synthetic_weights": is_synth,
        "bf16_mb": round(V * D * 2 / (1024 * 1024), 1),
        "int8_mb": round(V * D / (1024 * 1024), 1),
        "shape_stream_ms": shape_stream_ms,
        "shape_stream_gb_s": shape_stream_gb_s,
        "exact_argmax_matches": f"{exact_matches}/{M}",
        "bf16_kernel_matches": f"{exact_bf16_kernel_matches}/{M}",
        "pt_bf16_rep_matches_fp32": pt_bf16_matches_fp32,
        "fp8_rep_matches_fp32": fp8_matches_fp32,
        "fp8_rep_matches_pt_bf16": fp8_matches_pt_bf16,
        "interval_violations": interval_viols,
        "overflows": overflows,
        "survivors_med": med_surv,
        "survivors_p95": p95_surv,
        "survivors_max": s_sorted[-1],
        "survivors_rep": surv_counts[rep_idx],
        "pruned_frac": round(1.0 - mean_surv / V, 6),
        "best_int8_cfg": f"rpw={rpw_i8},ldcs={ldcs_i8}",
        "best_bf16_cfg": f"rpw={rpw_bf},ldcs={ldcs_bf}",
        "pytorch_bf16_us": {"med": pt_bf16_med, "p95": pt_bf16_p95, "gb_s": round(bf16_pt_gbs, 1), "pct_live_stream": pct_stream(bf16_pt_gbs)},
        "custom_bf16_us": {"med": cu_bf16_med, "p95": cu_bf16_p95, "gb_s": round(bf16_cu_gbs, 1), "pct_live_stream": pct_stream(bf16_cu_gbs)},
        "fp8_scaled_mm_dyn_us": {"med": fp8_dyn_med, "p95": fp8_dyn_p95},
        "custom_int8_scan_us": {"med": cu_i8_scan_med, "p95": cu_i8_scan_p95, "gb_s": round(i8_scan_gbs, 1), "pct_live_stream": pct_stream(i8_scan_gbs)},
        "custom_int8_full_us": {"med": cu_i8_full_med, "p95": cu_i8_full_p95, "gb_s": round(i8_full_gbs, 1), "pct_live_stream": pct_stream(i8_full_gbs)},
        "custom_int8_graph_us": {"med": cu_i8_graph_med, "p95": cu_i8_graph_p95},
        "verify_overhead_us": verify_overhead_us,
        "bw_efficiency_vs_custom_bf16_pct": eff_vs_cubf16,
        "speedup_vs_pytorch_bf16": round(pt_bf16_med / cu_i8_full_med, 2),
        "speedup_graph_vs_pytorch_bf16": round(pt_bf16_med / cu_i8_graph_med, 2),
        "speedup_vs_custom_bf16": round(cu_bf16_med / cu_i8_full_med, 2),
        "speedup_graph_vs_custom_bf16": round(cu_bf16_med / cu_i8_graph_med, 2),
        "speedup_vs_fp8_scaled_mm": round(fp8_dyn_med / cu_i8_full_med, 2),
    }

    print(
        f"[{label:24s}] {V}x{D} (STR={shape_stream_gb_s:.1f}GB/s) | exact={exact_matches}/{M} surv med={med_surv} max={s_sorted[-1]} | "
        f"PT_BF16={pt_bf16_med:7.1f}us ({bf16_pt_gbs:5.1f}GB/s, {pct_stream(bf16_pt_gbs):4.1f}% STR) | "
        f"CU_BF16={cu_bf16_med:7.1f}us ({bf16_cu_gbs:5.1f}GB/s, {pct_stream(bf16_cu_gbs):4.1f}% STR) | "
        f"FP8_dyn={fp8_dyn_med:7.1f}us | "
        f"CU_I8={cu_i8_full_med:7.1f}us ({i8_full_gbs:5.1f}GB/s, {pct_stream(i8_full_gbs):4.1f}% STR, eff_vs_CUBF16={eff_vs_cubf16:.1f}%, ovh={verify_overhead_us:4.1f}us) | "
        f"vs_PT={res['speedup_vs_pytorch_bf16']:.2f}x (gr={res['speedup_graph_vs_pytorch_bf16']:.2f}x) "
        f"vs_CU_BF16={res['speedup_vs_custom_bf16']:.2f}x vs_FP8={res['speedup_vs_fp8_scaled_mm']:.2f}x"
    )
    del W_q, scale, radius, ws
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.perf_counter()
    print(f"[Hardware] {torch.cuda.get_device_name(0)} | cc={torch.cuda.get_device_capability(0)}")
    ext = compile_extension()
    run_unit_tests(ext)
    hw_telemetry = measure_live_hardware()

    results = {}

    # 1. Qwen3-Reranker-0.6B (real weights + 64 real decode hidden states)
    print("\n--- Loading Qwen3-Reranker-0.6B ---")
    W06, H06, _ = prev_lit.extract_hidden_and_lm_head(base_lit.MODEL_06B_DIR, Qwen3ForCausalLM, True, M_steps=64)
    results["Qwen3-Reranker-0.6B"] = audit_and_benchmark_shape(ext, "Qwen3-Reranker-0.6B", W06, H06, False)
    del W06, H06
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Qwen3-Embedding-4B (real weights + 64 real decode hidden states)
    print("\n--- Loading Qwen3-Embedding-4B ---")
    W4b, H4b, _ = prev_lit.extract_hidden_and_lm_head(base_lit.MODEL_4B_DIR, Qwen3Model, False, M_steps=64)
    results["Qwen3-Embedding-4B"] = audit_and_benchmark_shape(ext, "Qwen3-Embedding-4B", W4b, H4b, False)
    del W4b, H4b
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Inkling-2-Mini (real model.llm.unembed.weight[:200058] + 32 real decode hidden states from Step 2)
    print("\n--- Loading Inkling-2-Mini real unembed + probe ---")
    assert INKLING_PROBE.exists(), f"Missing {INKLING_PROBE}; run spark_inkling2_moe_audit.py first!"
    probe = torch.load(INKLING_PROBE, map_location="cpu", weights_only=True)
    v_unpad = int(probe["vocab_unpadded"])
    with safe_open(str(INKLING_CKPT), framework="pt", device=DEVICE) as f:
        W_ink = f.get_tensor("model.llm.unembed.weight")[:v_unpad].to(torch.bfloat16).contiguous()
    H_ink = probe["H_bf16"].to(device=DEVICE, dtype=torch.bfloat16).contiguous()
    exact_saved = probe["exact_top1"].to(DEVICE)
    # Cross-check loaded unembed matches exact argmax captured during Inkling-2-Mini decode
    recheck_top1 = (H_ink.float() @ W_ink.float().t()).argmax(dim=-1)
    assert (recheck_top1 == exact_saved).all(), "Inkling unembed probe argmax mismatch!"
    print(f"[Inkling Probe] Verified {len(H_ink)}/{len(H_ink)} exact unembed argmax matches.")
    results["Inkling-2-Mini"] = audit_and_benchmark_shape(ext, "Inkling-2-Mini", W_ink, H_ink, False)
    del W_ink, H_ink, probe
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Gemma3-27B synthetic shape (262144 x 5376): aligned realistic-margin AND unaligned Gaussian
    print("\n--- Benchmarking Gemma3-27B Synthetic Shapes (262144 x 5376) ---")
    torch.manual_seed(42)
    V27, D27 = 262144, 5376
    W27 = (torch.randn(V27, D27, dtype=torch.bfloat16, device=DEVICE) * 0.02).contiguous()

    # Realistic-margin query (~margin 3.0) mimicking real decode hidden states
    H27_aligned = []
    for m in range(16):
        tgt = (m * 12347 + 77) % V27
        row_u = W27[tgt].float() / torch.linalg.vector_norm(W27[tgt].float())
        noise = torch.randn(D27, device=DEVICE)
        noise = noise / torch.linalg.vector_norm(noise)
        h_v = (12.0 * row_u + 18.0 * noise).to(torch.bfloat16)
        H27_aligned.append(h_v)
    H27_al = torch.stack(H27_aligned, dim=0).contiguous()
    results["Gemma3-27B_synth_aligned"] = audit_and_benchmark_shape(ext, "Gemma3-27B_synth_aligned", W27, H27_al, True)

    # Worst-case purely unaligned Gaussian queries
    H27_rand = (torch.randn(16, D27, dtype=torch.bfloat16, device=DEVICE) * 0.35).contiguous()
    results["Gemma3-27B_synth_gauss"] = audit_and_benchmark_shape(ext, "Gemma3-27B_synth_gauss", W27, H27_rand, True)
    del W27, H27_al, H27_rand
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "hardware": torch.cuda.get_device_name(0),
        "hardware_telemetry": hw_telemetry,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "unit_tests": "PASSED (bijection, all-negative, s_hat<1e-3, BF16 parity, CUDAGraph)",
        "benchmarks": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_JSON} in {out['runtime_s']}s")


if __name__ == "__main__":
    main()
