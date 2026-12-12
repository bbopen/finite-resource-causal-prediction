#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
void residuals(int,double*);
double replay_bias(int,const double*,const double*,bool);
#define CUDA(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));exit(2);}}while(0)
__global__ void sweep(int n,const double* base,const double* h,double* next,double goal,bool obstacle){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*n*n)return;
    int z=i%n,y=i/n%n,x=i/(n*n),xx=n*n;
    double a=90,b=.002*x+1.7*x*z/(x+.01),c=1.1*x,d=.93*y,e=.96*z;
    double rhs=base[(x*(n+1)+y)*(n+1)+z]-goal;
    if(x+1<n)rhs+=a*h[i+xx];if(x)rhs+=b*h[i-xx];
    if(y+1<n)rhs+=c*h[i+n];if(y && z+1<n)rhs+=d*h[i-n+1];if(z)rhs+=e*h[i-1];
    double val=rhs/(a+b+c+d+e);
    next[i]=obstacle?fmax(0.,val):val;
}
#include "mix.inc"
#include "biasio.hpp"
int main(int argc,char**argv){
    assert(argc==4);
    int n=atoi(argv[1]),steps=atoi(argv[3]),num=n*n*n,halo=(n+1)*(n+1)*(n+1);
    double goal=atof(argv[2]);
    std::vector<double> base(halo),h(num);
    residuals(n+1,base.data());
    double *a,*b,*r;
    CUDA(cudaMalloc(&a,num*sizeof(double)));CUDA(cudaMalloc(&b,num*sizeof(double)));
    CUDA(cudaMalloc(&r,halo*sizeof(double)));CUDA(cudaMemcpy(r,base.data(),halo*sizeof(double),cudaMemcpyHostToDevice));
    bool obstacle=!std::getenv("SHIFT");
    if(!obstacle)std::fill(h.begin(),h.end(),std::atof(std::getenv("SHIFT")));
    CUDA(cudaMemcpy(a,h.data(),num*sizeof(double),cudaMemcpyHostToDevice));
    if(std::getenv("MIX"))accelerated(n,steps,goal,r,a,b);
    else for(int i=0;i<steps;i++){
        sweep<<<(num+255)/256,256>>>(n,r,a,b,goal,obstacle);std::swap(a,b);
    }
    CUDA(cudaMemcpy(h.data(),a,num*sizeof(double),cudaMemcpyDeviceToHost));
    if(std::getenv("AUTO")){
        for(int pass=0;pass<2;pass++){
            int i=(50*n+50)*n+50;
            double delta=base[(50*(n+1)+50)*(n+1)+50]+90*(h[i+n*n]-h[i])
                +(.002*50+1.7*2500/50.01)*(h[i-n*n]-h[i])+55*(h[i+n]-h[i])
                +46.5*(h[i-n+1]-h[i])+48*(h[i-1]-h[i]);
            goal+=1.04*(delta-goal);
            printf("adjusted target %.12g\n",goal);
            accelerated(n,std::atoi(std::getenv("AUTO")),goal,r,a,b);
            CUDA(cudaMemcpy(h.data(),a,num*sizeof(double),cudaMemcpyDeviceToHost));
        }
    }
    if(const char* file=std::getenv("SAVE")){
        FILE* out=fopen(file,"wb");assert(out);transfer_bias(out,n,h,true);assert(!fclose(out));
    }
    double hi=replay_bias(n,h.data(),base.data(),false);
    h[0]-=1+std::abs(hi);
    assert(replay_bias(n,h.data(),base.data(),true)>hi);
    printf("corrupted origin rejected\n%a\n",hi);
    CUDA(cudaFree(a));CUDA(cudaFree(b));CUDA(cudaFree(r));
}
