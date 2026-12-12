// The server is single-rank, with one request at a time. The arm byte is set between requests.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
extern "C" int proj(int,const void*,const void*,const void*,const void*,void*,int,cudaStream_t);
extern "C" int screen(const void*,const void*,void**,int,void*,cudaStream_t);
namespace {
volatile unsigned char* arm;
unsigned last_mode=255; unsigned long long projections=0, heads=0;
void *lo[40], *ex[40], *hdr[40], *dense[40], *head, *buf[17];
void check(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"ablation CUDA: %s\n",cudaGetErrorString(e));abort();}}
void* alloc(size_t n){void* p;check(cudaMalloc(&p,n));return p;}
void* load(const std::string& name){
    std::string path=std::string(getenv("Q4_ABLATION_WEIGHTS"))+"/"+name;
    int fd=open(path.c_str(),O_RDONLY);struct stat st{};
    if(fd<0||fstat(fd,&st)){perror(path.c_str());abort();}
    void* map=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    if(map==MAP_FAILED)abort();
    void* gpu=alloc(st.st_size);check(cudaMemcpy(gpu,map,st.st_size,cudaMemcpyHostToDevice));
    munmap(map,st.st_size);close(fd);return gpu;
}
}
extern "C" void q4init(){
    if(arm)return;
    int fd=open(getenv("Q4_ABLATION_MODE"),O_RDONLY);if(fd<0)abort();
    arm=(unsigned char*)mmap(nullptr,1,PROT_READ,MAP_SHARED,fd,0);close(fd);if((void*)arm==MAP_FAILED)abort();
    for(int i=0;i<40;i++){
        std::string prefix=std::to_string(i)+".";
        if(access((std::string(getenv("Q4_ABLATION_WEIGHTS"))+"/"+prefix+"low").c_str(),R_OK))continue;
        lo[i]=load(prefix+"low");ex[i]=load(prefix+"ex");hdr[i]=load(prefix+"hdr");dense[i]=load(prefix+"dense");
    }
    head=load("head");buf[0]=load("head.q");buf[1]=load("head.s");buf[2]=load("head.r");
    constexpr size_t v=248320,m=16,b=(v+127)/128;
    const size_t bytes[]={2048*4,m*4,m*v*4,m*b*4,m*b*4,m*b*8,m*4,m*8192*4,m*4,m*4,4,m*v*2,m*2*2,m*2*8};
    for(int i=0;i<14;i++)buf[i+3]=alloc(bytes[i]);
    fprintf(stderr,"ablation buffers ready\n");
}
extern "C" unsigned q4mode(){
    const unsigned m=arm?*arm-'0':0;
    if(m!=last_mode){
        if(last_mode!=255)fprintf(stderr,"ablation launch sites arm=%u projections=%llu heads=%llu\n",last_mode,projections,heads);
        last_mode=m;projections=0;heads=0;
    }
    return m;
}
extern "C" int q4project(size_t layer,size_t rows,const void* x,void* y,cudaStream_t s){
    const unsigned mode=q4mode(); if(rows>16 || !(mode&5))return 0;
    if(layer>=40||!lo[layer])abort();
    ++projections; bool pack=mode&1;
    check((cudaError_t)proj(pack,x,pack?lo[layer]:dense[layer],ex[layer],hdr[layer],y,rows,s));return 1;
}
extern "C" int q4head(size_t rows,const void* x,void* y,cudaStream_t s){
    if(!(q4mode()&2)||rows>16)return 0;
    ++heads; check((cudaError_t)screen(x,head,buf,rows,y,s));return 1;
}
