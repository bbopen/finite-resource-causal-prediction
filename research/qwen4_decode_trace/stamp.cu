#include <cuda_runtime.h>
#include <cstdint>

// CUDA's global nanosecond timer is comparable across SMs and streams.
__global__ void stamp_kernel(uint64_t* slot) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *slot = now;
}

extern "C" void stamp(uint64_t* slot, cudaStream_t stream) {
    stamp_kernel<<<1, 1, 0, stream>>>(slot);
}
