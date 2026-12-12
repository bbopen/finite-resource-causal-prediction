"""Bind the two pinned CUDA implementations without a Python interpreter in TensorFold."""
from pathlib import Path
import re
import sys

engine, exact, build=map(Path,sys.argv[1:])
kdir=engine/"zig/kernels/cuda"
original=(kdir/"qmmf.cu").read_text()
tile=original[:original.index("template <int MODE",original.index("static constexpr int SMEM"))]
body=(kdir/"qmmf_body.cuh").read_text()
copy="cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);"
assert body.count(copy)==1
body=body.replace(copy,"""
            if constexpr (!PACK) { """+copy+""" } else {
                size_t idx=((size_t(n0/64+t)*KG+g)*TILE_BYTES+off*16)/2;
                unsigned header=hdr[idx/128], within=idx%128;
                const unsigned char* codes=exp+size_t(header>>9)*64;
                uint4 vec; unsigned pair[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    unsigned p=0;
                    #pragma unroll
                    for(int b=0;b<2;b++){
                        unsigned a=within+2*j+b, sm=w[idx+2*j+b];
                        unsigned e=(header&256)?codes[a]:(header&255)+((codes[a/2]>>(4*(a%2)))&15);
                        p|=(((sm&128)<<8)|(e<<7)|(sm&127))<<(16*b);
                    }
                    pair[j]=p;
                }
                vec=make_uint4(pair[0],pair[1],pair[2],pair[3]);
                *reinterpret_cast<uint4*>(pw+c*16)=vec;
            }""")
src=tile+"""template<bool PACK>
__global__ __launch_bounds__(128) void eval(const __nv_bfloat16* x,const unsigned char* w,const unsigned char* exp,const unsigned* hdr,void* out,int M){
constexpr int MODE=BF16,BM=16,BN=64,WM=1,WN=4,STAGES=4,N=12352,K=2048,SK=1,npad=12416,ldx=2048,group=1;
constexpr bool F32=false,CLUSTER=false,FUSE=false;
const unsigned char* bs=nullptr; float* part=nullptr; float scale=1.0f;
"""+body+"""}
}
extern "C" int proj(int packed,const void *x,const void *lo,const void *ex,const void *hdr,void *y,int rows,cudaStream_t s){
if(rows<1||rows>16)return -1;
#define ARGS (const __nv_bfloat16*)x,(const unsigned char*)lo,(const unsigned char*)ex,(const unsigned*)hdr,y,rows
if(packed) tf_qmmf::eval<true><<<193,128,40960,s>>>(ARGS);
else tf_qmmf::eval<false><<<193,128,40960,s>>>(ARGS);
return cudaGetLastError();
}
"""
(build/"projection.cu").write_text(src)

src=(exact/"csrc/exact_lm_head.cu").read_text()
pre=src[:src.index("void bf16_bmax_forward(")].replace("#include <torch/extension.h>","").replace("#include <c10/cuda/CUDAStream.h>","")
pos=src.index("const bool use_m1_simt",src.index("void int8_bound_pruned_forward("))
code=src[pos:src.index("\n}",pos)]
fields=["W_q","scale","radius","h_f32_buf","h_norm_buf","U_buf","bmax_val","bmax_id","bmax_pack","thresh_ord","cand_ids","counts","overflow_flags","any_overflow","y_bf16_fallback","out_vals","out_ids"]
def pointer(m):
    name,typ=m.groups()
    if typ=="at::BFloat16":typ="__nv_bfloat16"
    return f"reinterpret_cast<{typ}*>(buf[{fields.index(name)}])"
code=re.sub(r"(\w+)\.data_ptr<([^>]+)>\(\)",pointer,code)
assert "TORCH" not in code and "torch::" not in code
(build/"head.cu").write_text(pre+"""
__global__ void scatter_best(unsigned short* out,const unsigned short* vals,const int64_t* ids,int n,int V){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*V){int r=i/V; out[i]=(ids[r*2]==i%V)?vals[r*2]:0xff80;}
}
extern "C" int screen(const __nv_bfloat16* h_ptr,const __nv_bfloat16* w_ptr,void** buf,int M,void *logits,cudaStream_t stream){
constexpr int D=2048,V=248320,K_top=2,max_cand=8192,B=(V+127)/128;
if(M<1||M>16)return -1;
"""+code+"""
scatter_best<<<(M*V+255)/256,256,0,stream>>>((unsigned short*)logits,(unsigned short*)buf[15],(int64_t*)buf[16],M,V);
return cudaGetLastError();}
""")
