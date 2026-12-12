#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <unordered_map>
#include "state.hpp"
#include "block_rows.inc"
using Val=int64_t;
constexpr Val one=1000000000000LL;
std::unordered_map<State,Val,Hash> witness;
std::unordered_map<State,Val,Hash> outside;
Val lookup(State s){
    if(goal(s))return one;
    auto it=witness.find(s);
    if(it!=witness.end())return it->second;
    auto [j,added]=outside.emplace(s,one);
    if(added && !possible(s))j->second=0;
    return j->second;
}
bool supersolution(State s,Val bound){
    bool ok=true;
    actions(s,[&](int,int p,State a,State b){
        ok &= p*lookup(a)+(10-p)*lookup(b)<=10*bound;
    });
    return ok;
}
int main(){
    uint64_t row[3];
    while(size_t n=fread(row,1,sizeof(row),stdin)){
        assert(n==sizeof(row));State s{row[0],row[1]};
        assert(valid(s) && !goal(s) && possible(s) && row[2]<one);
        assert(witness.emplace(s,row[2]).second);
    }
    assert(!ferror(stdin));
    for(auto [s,v]:witness)assert(supersolution(s,v));
    Val u=lookup(init);assert(witness.count(init));
    witness[init]=0;assert(!supersolution(init,0));
    printf("replayed %zu interior rows, zeroed initial row rejected\n%lld\n",witness.size(),(long long)u);
}
