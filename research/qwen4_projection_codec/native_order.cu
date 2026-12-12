#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// 16 ordered partial sums per row. A storage tile contains eight values for
// each of those lanes, so vector loads preserve increasing column order.
template<bool Packed,int Threads>
__global__ void matched(const uint16_t* d,const uint8_t* l,const uint8_t* e,
                        const uint32_t* h,const uint16_t* x,uint16_t* y,int cols) {
    extern __shared__ float sx[];
    for (int i=threadIdx.x;i<cols;i+=Threads) sx[i]=__uint_as_float(uint32_t(x[i])<<16);
    __syncthreads();
    const int lane=threadIdx.x%16, row=blockIdx.x*(Threads/16)+threadIdx.x/16;
    float sum=0.0f;
    for (int c=0;c<cols;c+=128) {
        const int tile=(row/8)*(cols/128)*8+(c/128)*8+row%8;
        uint2 sm, xp;
        uint4 bf;
        bool raw=false;
        unsigned base=0;
        if constexpr (Packed) {
            sm=reinterpret_cast<const uint2*>(l+tile*128)[lane];
            const unsigned m=h[tile];
            const uint8_t* ep=e+(m>>9)*64;
            raw=m&256; base=m&255;
            if (raw) xp=reinterpret_cast<const uint2*>(ep)[lane];
            else xp=make_uint2(reinterpret_cast<const uint32_t*>(ep)[lane],0);
        } else {
            bf=reinterpret_cast<const uint4*>(d+tile*128)[lane];
        }
        #pragma unroll
        for (int j=0;j<8;++j) {
            unsigned bits;
            if constexpr (Packed) {
                const unsigned sign_mant=((j<4?sm.x:sm.y)>>(8*(j%4)))&255;
                const unsigned exp=raw ? (((j<4?xp.x:xp.y)>>(8*(j%4)))&255)
                                       : (base+((xp.x>>(4*j))&15));
                bits=((sign_mant&128)<<8)|(exp<<7)|(sign_mant&127);
            } else {
                const unsigned pair=j<2?bf.x:j<4?bf.y:j<6?bf.z:bf.w;
                bits=(pair>>(16*(j%2)))&65535u;
            }
            sum=__fmaf_rn(__uint_as_float(bits<<16),sx[c+lane+16*j],sum);
        }
    }
    #pragma unroll
    for (int offset=8;offset;offset/=2)
        sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,offset,16));
    if (lane==0) y[row]=__bfloat16_as_ushort(__float2bfloat16_rn(sum));
}

template<int T> void launch(bool packed,const uint16_t* d,const uint8_t* l,const uint8_t* e,
                            const uint32_t* h,const uint16_t* x,uint16_t* y,int n,int k,cudaStream_t s) {
    if(packed) matched<true,T><<<n/(T/16),T,k*sizeof(float),s>>>(d,l,e,h,x,y,k);
    else matched<false,T><<<n/(T/16),T,k*sizeof(float),s>>>(d,l,e,h,x,y,k);
}
extern "C" int run(int packed,int threads,const uint16_t* d,const uint8_t* l,const uint8_t* e,
                   const uint32_t* h,const uint16_t* x,uint16_t* y,int n,int k,cudaStream_t s) {
    if (threads != 64 && threads != 128 && threads != 256) return -1;
    if (n <= 0 || k <= 0 || n % (threads / 16) || n % 8 || k % 128) return -1;
    if(threads==64) launch<64>(packed,d,l,e,h,x,y,n,k,s);
    else if(threads==128) launch<128>(packed,d,l,e,h,x,y,n,k,s);
    else if(threads==256) launch<256>(packed,d,l,e,h,x,y,n,k,s);
    else return -1;
    return cudaGetLastError();
}
