#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include HEADER
#pragma STDC FENV_ACCESS ON
// Horner evaluation on nonnegative integer arguments preserves upper bounds
// at every multiplication. Cache the x,y evaluations for successive z.
void residuals(int n,double* out){
    assert(!fesetround(FE_UPWARD));
    static_assert(std::numeric_limits<double>::is_iec559);
    volatile double one=1., half_ulp=0x1p-53;
    assert(fegetround()==FE_UPWARD && one+half_ulp==0x1.0000000000001p0);
    for(int x=0;x<n;x++)for(int y=0;y<n;y++){
        double c[6]={};
        for(int k=0;k<6;k++){
            for(int j=5;j>=0;j--){
                double a=0;
                for(int i=5;i>=0;i--)a=a*x+coeff[std::min(x,5)][i][j][k];
                c[k]=c[k]*y+a;
            }
        }
        for(int z=0;z<n;z++){
            double p=0;
            for(int k=5;k>=0;k--)p=p*z+c[k];
            out[(x*n+y)*n+z]=100*p/(100*x+1);
        }
    }
    assert(!fesetround(FE_TONEAREST));
}
double replay_bias(int n,const double* d,const double* base,bool bad){
    assert(!fesetround(FE_UPWARD));
    auto at=[&](int x,int y,int z){
        return (x<0||y<0||z<0||x>=n||y>=n||z>=n)?0.:d[(x*n+y)*n+z];
    };
    double hi=-INFINITY;
    int wx=0,wy=0,wz=0;
    for(int x=0;x<=n;x++)for(int y=0;y<=n;y++)for(int z=0;z<=n;z++){
        int i=(x*(n+1)+y)*(n+1)+z;
        long long v=100*x+1,m=1000*v;
        double h=at(x,y,z);
        double q=90*m*(at(x+1,y,z)-h);
        q+=(2*x*v+170000LL*x*z)*(at(x-1,y,z)-h);
        q+=1100*x*v*(at(x,y+1,z)-h);
        q+=930*y*v*(at(x,y-1,z+1)-h);
        q+=960*z*v*(at(x,y,z-1)-h);
        double r=base[i]+q/m;
        assert(std::isfinite(r));
        if(!bad && ((x==0 && y==0 && z==0) || (x==1 && y==2 && z==3) ||
            (x==4 && y==75 && z==50) || (x==n && y==75 && z==50) ||
            (x==55 && y==n && z==65) || (x==87 && y==77 && z==n) ||
            (x==n-1 && y==n-1 && z==n-1))){
            std::printf("sample %d %d %d %a %a %a %a %a %a %a\n",x,y,z,r,h,
                at(x+1,y,z),at(x-1,y,z),at(x,y+1,z),at(x,y-1,z+1),at(x,y,z-1));
        }
        if(!bad && x==50 && y==50 && z==50) std::printf("anchor residual %.12g\n",r);
        if(r>hi){hi=r;wx=x;wy=y;wz=z;}
    }
    assert(!fesetround(FE_TONEAREST));
    if(!bad)std::printf("worst finite row %d %d %d\n",wx,wy,wz);
    return hi;
}
