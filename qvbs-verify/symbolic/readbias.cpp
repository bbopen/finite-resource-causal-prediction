#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
#include "biasio.hpp"
#include <cstdlib>
void residuals(int,double*);
double replay_bias(int,const double*,const double*,bool);
int main(int argc,char**argv){
    assert(argc==2);
    int n=atoi(argv[1]);assert(n>=140 && n<=400);
    std::vector<double> h(n*n*n),r((n+1)*(n+1)*(n+1));
    transfer_bias(stdin,n,h,false);assert(getc(stdin)==EOF);
    residuals(n+1,r.data());
    double hi=replay_bias(n,h.data(),r.data(),false);
    h[0]-=1+std::abs(hi);assert(replay_bias(n,h.data(),r.data(),true)>hi);
    printf("corrupted origin rejected\n%a\n",hi);
}
