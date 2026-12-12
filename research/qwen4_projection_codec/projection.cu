#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// A tile contains four consecutive BF16 weights per lane. Low bytes store
// the sign and seven mantissa bits. Exponents are either four-bit offsets
// from the tile minimum or eight-bit literals.
template<bool Packed, int Warps, int Threads>
__global__ void project(const uint16_t* dense, const uint8_t* low,
                        const uint8_t* exps, const uint32_t* header,
                        const uint16_t* x, uint16_t* y, int rows, int cols) {
    constexpr int rows_per_cta = Threads / (32 * Warps);
    __shared__ float partial[rows_per_cta][Warps];
    const int lane = threadIdx.x % 32;
    const int group = threadIdx.x / 32 % Warps;
    const int local_row = threadIdx.x / (32 * Warps);
    const int row = blockIdx.x * rows_per_cta + local_row;
    float sum = 0.0f;
    for (int c = group * 128; c < cols && row < rows; c += 128 * Warps) {
        const int i = row * cols + c + 4 * lane;
        uint2 w;
        if constexpr (Packed) {
            const uint32_t meta = header[(row * cols + c) / 128];
            const uint8_t* ep = exps + (meta >> 9) * 64;
            const unsigned base = meta & 255;
            const bool literal = meta & 256;
            const uint32_t mant = *reinterpret_cast<const uint32_t*>(low + i);
            const uint32_t codes = literal ? reinterpret_cast<const uint32_t*>(ep)[lane]
                                           : reinterpret_cast<const uint16_t*>(ep)[lane];
            w = make_uint2(0,0);
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const uint32_t sm = (mant >> (j*8)) & 255;
                const uint32_t e = literal ? ((codes >> (8*j)) & 255)
                                           : (base + ((codes >> (4*j)) & 15));
                const uint32_t bits = ((sm & 128) << 8) | (e << 7) | (sm & 127);
                if (j < 2) w.x |= bits << (16*(j%2));
                else w.y |= bits << (16*(j%2));
            }
        } else {
            w = reinterpret_cast<const uint2*>(dense + i)[0];
        }
        const uint2 h = reinterpret_cast<const uint2*>(x+c)[lane];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const uint32_t a = j<2?w.x:w.y, b=j<2?h.x:h.y;
            const int shift = 16*(j%2);
            const float wf=__uint_as_float(((a>>shift)&65535u)<<16);
            const float hf=__uint_as_float(((b>>shift)&65535u)<<16);
            sum=__fmaf_rn(wf,hf,sum);
        }
    }
    #pragma unroll
    for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if constexpr (Warps>1) {
        if (lane==0) partial[local_row][group]=sum;
        __syncthreads();
        if (group!=0) return;
        sum=lane<Warps ? partial[local_row][lane] : 0.0f;
        #pragma unroll
        for (int d=Warps/2; d; d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
    }
    if (lane==0 && row<rows) y[row]=__bfloat16_as_ushort(__float2bfloat16_rn(sum));
}

template<int W, int T>
void launch(bool packed,const uint16_t* d,const uint8_t* l,const uint8_t* e,
            const uint32_t* h,const uint16_t* x,uint16_t* y,int rows,int cols,cudaStream_t s) {
    const int r=T/(32*W), grid=(rows+r-1)/r;
    if (packed) project<true,W,T><<<grid,T,0,s>>>(d,l,e,h,x,y,rows,cols);
    else project<false,W,T><<<grid,T,0,s>>>(d,l,e,h,x,y,rows,cols);
}
extern "C" int run(int packed,int warps,const uint16_t* d,const uint8_t* l,const uint8_t* e,
                   const uint32_t* h,const uint16_t* x,uint16_t* y,int rows,int cols,cudaStream_t s) {
    if (warps==1) launch<1,128>(packed,d,l,e,h,x,y,rows,cols,s);
    else if (warps==2) launch<2,128>(packed,d,l,e,h,x,y,rows,cols,s);
    else if (warps==4) launch<4,128>(packed,d,l,e,h,x,y,rows,cols,s);
    else if (warps==8) launch<8,256>(packed,d,l,e,h,x,y,rows,cols,s);
    else return -1;
    return cudaGetLastError();
}
