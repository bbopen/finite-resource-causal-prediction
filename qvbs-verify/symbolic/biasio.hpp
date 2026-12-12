// Four backward differences per z-line reduce storage for the smooth bias.
// Unsigned arithmetic makes the transform exactly invertible modulo 2^64.
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
inline void transfer_bias(FILE* file,int n,std::vector<double>&h,bool writing){
    constexpr int bits=37;
    std::vector<uint64_t> row(n);
    for(int i=0;i<n*n;i++){
        if(writing){
            for(int z=0;z<n;z++){
                double q=std::round(std::ldexp(h[i*n+z],bits));
                assert(std::isfinite(q) && std::abs(q)<(1LL<<53));
                row[z]=static_cast<uint64_t>(static_cast<int64_t>(q));
                h[i*n+z]=std::ldexp(q,-bits);
            }
            for(int d=0;d<4;d++)for(int z=n-1;z>=1;z--)row[z]-=row[z-1];
            assert(fwrite(row.data(),sizeof(uint64_t),n,file)==size_t(n));
        }else{
            assert(fread(row.data(),sizeof(uint64_t),n,file)==size_t(n));
            for(int d=0;d<4;d++)for(int z=1;z<n;z++)row[z]+=row[z-1];
            for(int z=0;z<n;z++){
                int64_t q; memcpy(&q,&row[z],sizeof(q));
                assert(q>-(1LL<<53) && q<(1LL<<53));
                h[i*n+z]=std::ldexp(double(q),-bits);
            }
        }
    }
}
