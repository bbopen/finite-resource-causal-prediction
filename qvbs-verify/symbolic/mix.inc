// Affine relative value iteration with uniformization. The finite anchor has a
// fixed bias. Every exit uses the exterior polynomial (zero finite correction).
#include <cublas_v2.h>
#include <array>
__device__ double residual(int n,const double* base,const double* h,int i,int x,int y,int z){
    int xx=n*n;double v=h[i];
    double r=base[(x*(n+1)+y)*(n+1)+z];
    r+=90*((x+1<n?h[i+xx]:0.)-v);
    if(x)r+=(.002*x+1.7*x*z/(x+.01))*(h[i-xx]-v);
    r+=1.1*x*((y+1<n?h[i+n]:0.)-v);
    if(y)r+=.93*y*((z+1<n?h[i-n+1]:0.)-v);
    if(z)r+=.96*z*(h[i-1]-v);
    return r;
}
__global__ void anchored(int n,const double* base,const double* h,double* next,double target,bool jump){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*n*n)return;
    int z=i%n,y=i/n%n,x=i/(n*n);
    double g=residual(n,base,h,(50*n+50)*n+50,50,50,50);
    double r=residual(n,base,h,i,x,y,z);
    if(jump){
        double rate=90+.002*x+1.7*x*z/(x+.01)+1.1*x+.93*y+.96*z;
        double anchor=90+.002*50+1.7*50*50/50.01+1.1*50+.93*50+.96*50;
        next[i]=h[i]+(r-target)/rate-(g-target)/anchor;
    }else next[i]=h[i]+(r-g)/(90+4.70*n);
}
// Small constrained least-squares system; used only to propose a bias.
void mixsolve(double a[9][10],int n,double* x){
    for(int j=0;j<n;j++){
        int p=j;for(int i=j+1;i<n;i++)if(fabs(a[i][j])>fabs(a[p][j]))p=i;
        for(int k=j;k<=n;k++)std::swap(a[p][k],a[j][k]);
        double v=a[j][j];assert(fabs(v)>1e-22);
        for(int k=j;k<=n;k++)a[j][k]/=v;
        for(int i=0;i<n;i++)if(i!=j){
            double b=a[i][j];for(int k=j;k<=n;k++)a[i][k]-=b*a[j][k];
        }
    }
    for(int i=0;i<n;i++)x[i]=a[i][n];
}
void accelerated(int n,int steps,double target,double* r,double*&a,double*&b){
    const int m=8,num=n*n*n;
    int chunk=std::getenv("CHUNK")?std::atoi(std::getenv("CHUNK")):96;
    bool jump=std::getenv("JUMP");
    cublasHandle_t handle;assert(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS);
    std::array<double*,m> hist,diff;
    for(int j=0;j<m;j++){
        CUDA(cudaMalloc(&hist[j],num*sizeof(double)));
        CUDA(cudaMalloc(&diff[j],num*sizeof(double)));
    }
    double gram[m][m]={}; const double minus=-1;
    for(int iter=0;iter*chunk<steps;iter++){
        int j=iter%m, size=std::min(m,iter+1);
        CUDA(cudaMemcpy(diff[j],a,num*sizeof(double),cudaMemcpyDeviceToDevice));
        for(int k=0;k<chunk;k++){
            anchored<<<(num+255)/256,256>>>(n,r,a,b,target,jump);std::swap(a,b);
        }
        // Store x - F(x) and F(x).
        assert(cublasDaxpy(handle,num,&minus,a,1,diff[j],1)==CUBLAS_STATUS_SUCCESS);
        CUDA(cudaMemcpy(hist[j],a,num*sizeof(double),cudaMemcpyDeviceToDevice));
        for(int i=0;i<size;i++){
            assert(cublasDdot(handle,num,diff[i],1,diff[j],1,&gram[i][j])==CUBLAS_STATUS_SUCCESS);
            gram[j][i]=gram[i][j];
        }
        double system[9][10]={},alpha[9]={};
        double norm=0;for(int i=0;i<size;i++)norm=std::max(norm,gram[i][i]);
        if(norm<1e-20)break;
        for(int i=0;i<size;i++){
            for(int k=0;k<size;k++)system[i][k]=gram[i][k]/norm;
            system[i][i]+=1e-13;system[i][size]=system[size][i]=1;
        }
        system[size][size+1]=1;mixsolve(system,size+1,alpha);
        CUDA(cudaMemset(a,0,num*sizeof(double)));
        for(int i=0;i<size;i++)assert(cublasDaxpy(handle,num,&alpha[i],hist[i],1,a,1)==CUBLAS_STATUS_SUCCESS);
    }
    cublasDestroy(handle);
    for(int j=0;j<m;j++){CUDA(cudaFree(hist[j]));CUDA(cudaFree(diff[j]));}
}
