// Fused probes for TensorFold Qwen4, K=2048, N=12352, M=1..16.
// Include the pinned upstream decoder and TensorFold MMA primitives at build time.
#include "qmmf_types.cuh"
#include "nwc_ops.cu"

namespace projection {
constexpr int K = 2048;
constexpr int N = 12352;
enum Format { StockCodes, Layout1, Layout1OperandOrder };

__device__ float group_scale(const uint8_t* scales, int col, int group) {
    const int index = (((col / 64 * 32 + group / 2) * 64 + col % 64) * 2 + group % 2);
    const unsigned s = scales[index];
    return __uint_as_float(s == 0 ? 0x00400000u : s == 255 ? 0x7fc00000u : s << 23);
}

template<Format F, int Warps, bool SplitK = false>
__global__ void fused(const uint32_t* x, const uint8_t* codes, const uint8_t* scales,
                      const uint8_t* data, const uint32_t* bases, const uint8_t* hdr,
                      const uint8_t* low, const uint32_t* lut, __nv_bfloat16* y, int rows) {
    extern __shared__ float partials[];
    __shared__ uint32_t table[F == StockCodes ? 1 : LUTN + 4];
    __shared__ uint32_t reorder[F == Layout1 ? Warps : 1][F == Layout1 ? 16*16 : 1];
    if constexpr (F != StockCodes) load_lut(table, lut, threadIdx.x, 32 * Warps);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile = SplitK ? blockIdx.x : blockIdx.x * Warps + warp;
    if (tile >= N / 16) return;
    const int r = lane / 4, q = lane % 4;
    const unsigned lut_address = __cvta_generic_to_shared(table);
    const auto* ranks = reinterpret_cast<const uint8_t*>(table + (F == StockCodes ? 0 : LUTN));
    float acc[2][4] = {};
    for (int cb = SplitK ? warp : 0; cb < 4; cb += SplitK ? Warps : 1) {
        Window window;
        if constexpr (F != StockCodes) window.setup(data, bases, hdr, tile*4 + cb, lane);
        #pragma unroll 1
        for (int sc = 0; sc < 16; ++sc) {
            const int g = cb * 16 + sc;
            uint32_t b[2][2][2]; // half group, output tile of eight columns, K pair
            if constexpr (F == StockCodes) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col8 = tile*2 + j;
                    const int base = (((col8/8*32 + g/2)*8 + col8%8)*32 + lane)*16;
                    const auto word = *reinterpret_cast<const uint2*>(codes + base + (g%2)*8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t w = h == 0 ? word.x : word.y;
                        b[h][j][0] = tf_common::fp8pair_unit(w & 65535, 0x7B807B80u);
                        b[h][j][1] = tf_common::fp8pair_unit(w >> 16, 0x7B807B80u);
                    }
                }
            } else {
                const uint4 cw = raw_words1<ELEM_FP8>(low + ((tile*64 + g)*32 + lane)*8);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t c0 = h ? cw.z : cw.x, c1 = h ? cw.w : cw.y;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint32_t e = window.pair<MAXR_FP8>(lut_address, 32-PEEK, ranks);
                            const uint32_t pair = two_bf16(p ? c1 : c0, e, 2*j);
                            if constexpr (F == Layout1)
                                reorder[warp][(8*j+r)*16 + 4*q + 2*h + p] = pair;
                            else b[h][j][p] = pair;
                        }
                    }
                }
                if constexpr (F == Layout1) {
                    __syncwarp();
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            #pragma unroll
                            for (int p = 0; p < 2; ++p)
                                b[h][j][p] = reorder[warp][(8*j+r)*16 + 8*h + 4*p + q];
                    __syncwarp();
                }
            }
            float d[2][4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kpair = g*16 + 8*h + q;
                const uint32_t a[4] = {
                    r < rows ? x[r*(K/2)+kpair] : 0,
                    r+8 < rows ? x[(r+8)*(K/2)+kpair] : 0,
                    r < rows ? x[r*(K/2)+kpair+4] : 0,
                    r+8 < rows ? x[(r+8)*(K/2)+kpair+4] : 0
                };
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (h == 0) qmm_frag::mma0(d[j], a, b[h][j][0], b[h][j][1]);
                    else qmm_frag::mma(d[j], a, b[h][j][0], b[h][j][1]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col = tile*16 + 8*j + 2*q + (e%2);
                    if constexpr (SplitK) {
                        const int row = r + (e/2)*8;
                        if (row < rows) partials[(g*rows+row)*16 + col%16] = d[j][e];
                    } else {
                        acc[j][e] = __fmaf_rn(d[j][e], group_scale(scales, col, g), acc[j][e]);
                    }
                }
        }
    }
    if constexpr (SplitK) {
        __syncthreads();
        for (int element = threadIdx.x; element < rows*16; element += blockDim.x) {
            const int col = tile*16 + element%16;
            float sum = 0;
            #pragma unroll 4
            for (int g = 0; g < 64; ++g)
                sum = __fmaf_rn(partials[g*rows*16 + element], group_scale(scales, col, g), sum);
            y[(element/16)*N + col] = __float2bfloat16_rn(sum);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = r+8*h, col = tile*16+8*j+2*q;
                if (row < rows)
                    *reinterpret_cast<__nv_bfloat162*>(y+row*N+col) =
                        __floats2bfloat162_rn(acc[j][2*h], acc[j][2*h+1]);
            }
    }
}

struct Inputs {
    const uint32_t* x;
    const uint8_t* codes;
    const uint8_t* scales;
    const uint8_t* data;
    const uint32_t* bases;
    const uint8_t* hdr;
    const uint8_t* low;
    const uint32_t* lut;
    __nv_bfloat16* y;
};

template<Format F, int Warps, bool SplitK = false>
int launch(Inputs v, int rows, cudaStream_t stream) {
    if (rows == 0) {
        if constexpr (SplitK) return cudaFuncSetAttribute(fused<F, Warps, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 64*16*16*sizeof(float));
        return cudaSuccess;
    }
    const int blocks = SplitK ? N/16 : (N/16+Warps-1)/Warps;
    const int shared_bytes = SplitK ? 64*rows*16*sizeof(float) : 0;
    fused<F, Warps, SplitK><<<blocks, 32*Warps, shared_bytes, stream>>>(
        v.x, v.codes, v.scales, v.data, v.bases, v.hdr, v.low, v.lut, v.y, rows);
    return cudaGetLastError();
}

template<Format F>
int dispatch(int config, Inputs v, int rows, cudaStream_t stream) {
    switch (config) {
        case 4: return launch<F, 4>(v, rows, stream);
        case 8: return launch<F, 8>(v, rows, stream);
        case 16: return launch<F, 16>(v, rows, stream);
        case -2: return launch<F, 2, true>(v, rows, stream);
        case -4: return launch<F, 4, true>(v, rows, stream);
        default: return cudaErrorInvalidValue;
    }
}
} // namespace projection

namespace tf_qmmf {
// Keep the stock activation/scale stages and its ordered FMA epilogue. Compressed
// weights bypass the shared-memory weight stage and feed the two MMA B registers.
template<int Stages>
struct NwcTile : Tile<MXFP8,16,64,1,4,Stages> {
    using Base = Tile<MXFP8,16,64,1,4,Stages>;
    static constexpr int W = 0;
    static constexpr int STAGE = (Base::X + Base::S + 127)/128*128;
};

template<int STAGES>
__global__ void __launch_bounds__(128) pipelined(projection::Inputs v, int M) {
    constexpr int MODE = MXFP8, BM=16, BN=64, WM=1, WN=4;
    constexpr bool CLUSTER=false, FUSE=false, F32=false;
    constexpr int N=projection::N, K=projection::K, SK=1, ldx=K, ldy=N, group=1;
    constexpr float scale=1;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(v.x);
    const auto* w = v.codes; // The NwcTile's zero-byte weight stage eliminates its copy loop.
    const auto* bs = v.scales;
    void* out = v.y;
    float* part = nullptr;
    #define TF_QMMF_STRIDED
    #include "qmmf_nwc_body.cuh"
    #undef TF_QMMF_STRIDED
}

template<int Stages>
int launch_pipeline(projection::Inputs v, int rows, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    pipelined<Stages><<<projection::N/64, 128, Stages*NwcTile<Stages>::STAGE, stream>>>(v, rows);
    return cudaGetLastError();
}
} // namespace tf_qmmf

// rows==0 opts the split-K kernel into the shared memory needed for 16 rows,
// before the caller enters CUDA graph capture. Negative configs split K.
extern "C" int project_nwc(int format, int config, const uint32_t* x, const uint8_t* codes,
    const uint8_t* scales, const uint8_t* data, const uint32_t* bases, const uint8_t* hdr,
    const uint8_t* low, const uint32_t* lut, __nv_bfloat16* y, int rows, cudaStream_t stream) {
    using namespace projection;
    if (rows < 0 || rows > 16) return cudaErrorInvalidValue;
    Inputs v{x, codes, scales, data, bases, hdr, low, lut, y};
    switch (format) {
        case StockCodes: return dispatch<StockCodes>(config, v, rows, stream);
        case Layout1: return dispatch<Layout1>(config, v, rows, stream);
        case Layout1OperandOrder: return dispatch<Layout1OperandOrder>(config, v, rows, stream);
        case 3:
            switch (config) {
                case 2: return tf_qmmf::launch_pipeline<2>(v, rows, stream);
                case 3: return tf_qmmf::launch_pipeline<3>(v, rows, stream);
                case 4: return tf_qmmf::launch_pipeline<4>(v, rows, stream);
                case 6: return tf_qmmf::launch_pipeline<6>(v, rows, stream);
                default: return cudaErrorInvalidValue;
            }
        default: return cudaErrorInvalidValue;
    }
}
