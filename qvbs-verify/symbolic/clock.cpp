#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
// Event-level enumeration; all accumulated quantities are exact integer ticks.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
#include "sender.inc"
constexpr int N=32*2*16*128;
int id(Sender s){
    int pos=4*((s.freq-1)/2)+(s.freq%2==1?0:s.send);
    assert(s.freq>=1 && s.freq<=16 && (s.freq%2==0 || s.send==1));
    assert(s.rep>=1 && s.rep<=128 && s.c>=1 && s.c<=16 && s.train>=0 && s.train<=1);
    return (((pos*2+s.train)*16+s.c-1)*128+s.rep-1);
}
std::array<Sender,N> sender;
std::array<int,N> tick,nap;
struct Reply {int elapsed, end;};
Reply scan(int s,int channel,int half){
    int t=0;
    while(!success(sender[s],channel)){
        t+=2048;
        assert(t<65536);
        channel=(channel+half)%32;
        half^=1;
        s=nap[s];
    }
    while(!hear(sender[s],channel)){
        s=tick[s];
        assert(++t<65536);
    }
    return {t+2,tick[tick[s]]};
}
std::vector<int> cache(N*64,-1);
int next_reply(int s,int total,int phase){
    int z=phase+total;
    int channel=(1+z/4096)%32, half=z/2048%2;
    int &r=cache[(s*32+channel)*2+half];
    if(r<0)r=scan(s,channel,half).elapsed;
    return r;
}
int main(){
    for(int freq=1;freq<=16;freq++)for(int send=1;send<=(freq%2?1:3);send++)
    for(int train=0;train<2;train++)for(int c=1;c<=16;c++)for(int rep=1;rep<=128;rep++){
        Sender s{send,freq,train,c,rep};
        sender[id(s)]=s;
        tick[id(s)]=id(advance(s,0));
        nap[id(s)]=id(advance(s,1));
    }
    int lo=65536,hi=0,lo2=1<<30,hi2=0;
    std::array<std::pair<int,int>,4> arg;
    for(int s=0;s<N;s++)for(int half=0;half<2;half++){
        auto first=scan(s,0,half);
        int t=first.elapsed, end=first.end;
        if(t<lo){lo=t;arg[0]={s,half*2048};}
        if(t>hi){hi=t;arg[1]={s,half*2048};}
        // Each summand changes at most once inside this half-period.
        // Breakpoints decrease by two modulo 2048. Scan them in sorted order.
        std::array<std::pair<int,int>,128> changes;
        int sum=0;
        for(int j=0;j<128;j++){
            int total=t+2*j;
            int v=next_reply(end,total,half*2048);
            sum+=total+v;
            int cut=2048-total%2048;
            changes[j]={cut,cut==2048?0:next_reply(end,total,half*2048+cut)-v};
            end=tick[tick[end]];
        }
        auto note=[&](int offset){
            if(sum<lo2){lo2=sum;arg[2]={s,half*2048+offset};}
            if(sum>hi2){hi2=sum;arg[3]={s,half*2048+offset};}
        };
        note(0);
        std::sort(changes.begin(),changes.end());
        for(auto [cut,delta]:changes){sum+=delta;if(cut<2048)note(cut);}
    }
    for(auto [i,z]:arg){auto [s,f,t,c,r]=sender[i];std::fprintf(stderr,"attainment send=%d freq=%d train=%d c=%d rep=%d z1=%d\n",s,f,t,c,r,z+1);}
    std::printf("%d %d %d %d\n",lo,hi,lo2,hi2);
}
