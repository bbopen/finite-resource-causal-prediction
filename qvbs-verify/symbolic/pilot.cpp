#include <cstdio>
#include <cmath>
#include <random>
int main(){
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u;
    int x=70,y=30,z=60,mx=0,my=0,mz=0;
    double time=0,zero=0;
    for(int i=0;i<30000000;i++){
        double a=90,b=.002*x+1.7*x*z/(x+.01),c=1.1*x,d=.93*y,e=.96*z,sum=a+b+c+d+e;
        time+=1/sum;if(!x)zero+=1/sum;
        double p=sum*u(rng);
        if((p-=a)<0)x++;else if((p-=b)<0)x--;else if((p-=c)<0)y++;else if((p-=d)<0)y--,z++;else z--;
        mx=std::max(mx,x);my=std::max(my,y);mz=std::max(mz,z);
    }
    printf("heuristic %.9f maxima %d %d %d\n",zero/time,mx,my,mz);
}
