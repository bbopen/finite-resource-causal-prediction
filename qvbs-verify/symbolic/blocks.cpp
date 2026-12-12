#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
// Frontier states have optimistic value one and pessimistic value zero.
// Only a complete-action supersolution or finite lower iterates leave the checker.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <queue>
#include <cmath>
#include "state.hpp"
#include "blocks.inc"
using Val=int64_t;
const Val scale=1000000000000LL;
struct Edge {int t,v,p;};
struct Node {State s;int start=-1,end=-1; Val l=0,u=scale;};
std::vector<Node> nodes;
std::unordered_map<State,int,Hash> ids;
std::vector<int> core;
std::vector<Edge> edges;
int intern(State s){
    if(goal(s))return 1;
    auto it=ids.find(s);
    if(it!=ids.end())return it->second;
    if(!possible(s)){ids.emplace(s,0);return 0;}
    int i=nodes.size(); ids.emplace(s,i);nodes.push_back({s});return i;
}
void expand(int i){
    if(i<2 || nodes[i].start>=0)return;
    int a=edges.size();
    actions(nodes[i].s,[&](int,int p,State s,State t){
        int j=intern(s),k=p==10?j:intern(t);
        edges.push_back({j,k,p});});
    nodes[i].start=a; nodes[i].end=edges.size();core.push_back(i);
}
Val backup(int i,bool upper){
    Val v=0;
    for(int j=nodes[i].start;j<nodes[i].end;j++){
        auto [a,b,p]=edges[j];
        Val x=upper?nodes[a].u:nodes[a].l,y=upper?nodes[b].u:nodes[b].l;
        v=std::max(v,(p*x+(10-p)*y+(upper?9:0))/10);
    }
    return v;
}
void solve(){
    for(int i:core)nodes[i].u=0;
    for(int h=0;;h++){
        bool change=false;
        for(auto it=core.rbegin();it!=core.rend();it++){
            int i=*it;Val v=backup(i,true);
            change|=v!=nodes[i].u;nodes[i].u=v;
            nodes[i].l=backup(i,false);
        }
        if(!change)break;
        assert(h<2000);
    }
    for(int i:core)assert(nodes[i].u>=backup(i,true));
}
#include "plans.inc"
#include "trials.inc"
int main(int argc,char**argv){
    assert(argc==2);
    int budget=std::atoi(argv[1]);
    nodes.resize(2);nodes[0].u=0;nodes[1].l=scale;
    int root=intern(init);expand(root);
    for(State s:seeds)expand(intern(s));
    if(std::getenv("PLANS"))seed_plans(root);
    if(std::getenv("TRIALS"))trials(root,budget);
    // Extend the core using upper-greedy paths. To avoid circulation on ties,
    // find a discounted secondary path to an informative boundary.
    while(true){
        solve();
        if((int)core.size()>=budget || (std::getenv("TRIALS") && nodes[root].u-nodes[root].l<100000))break;
        std::vector<float> score(nodes.size(),1);
        score[0]=score[1]=0;
        for(int i:core)score[i]=0;
        std::vector<int> policy(nodes.size(),-1);
        bool prune=std::getenv("PRUNE");
        std::vector<unsigned char> live(edges.size(),1),optimal(edges.size());
        for(int i:core)for(int j=nodes[i].start;j<nodes[i].end;j++){
            auto [a,b,p]=edges[j];
            Val v=(p*nodes[a].u+(10-p)*nodes[b].u+9)/10;
            optimal[j]=(v==nodes[i].u);
            if(prune)live[j]=(v>nodes[i].l);
        }
        for(int h=0;h<40;h++){
            for(auto it=core.rbegin();it!=core.rend();it++){
                int i=*it;
                float best=0;
                for(int j=nodes[i].start;j<nodes[i].end;j++){
                    auto [a,b,p]=edges[j];
                    if(!optimal[j] || !live[j])continue;
                    float f=(p*score[a]+(10-p)*score[b])*0.098f;
                    if(f>best){best=f;policy[i]=j;}
                }
                score[i]=best;
            }
        }
        // Mixture with other allowed actions exposes alternative policies.
        std::vector<double> mass(nodes.size()),next(mass),priority(mass);
        mass[root]=1;
        for(int h=0;h<60;h++){
            std::fill(next.begin(),next.end(),0);
            for(int i:core)if(mass[i]>1e-18 && nodes[i].end>nodes[i].start){
                for(int j=nodes[i].start;j<nodes[i].end;j++){
                    if(!live[j])continue;
                    auto [a,b,p]=edges[j];
                    double w=mass[i]*(0.15/(nodes[i].end-nodes[i].start)+(j==policy[i]?0.85:0));
                    next[a]+=w*p/10;next[b]+=w*(10-p)/10;
                }
            }
            for(size_t i=2;i<nodes.size();i++)if(nodes[i].start<0)priority[i]+=next[i];
            mass.swap(next);
        }
        std::vector<int> boundary;
        for(int i=2;i<(int)nodes.size();i++)if(nodes[i].start<0)boundary.push_back(i);
        if(boundary.empty())break;
        int k=std::min({(int)boundary.size(),budget-(int)core.size(),std::max(128,(int)core.size()/2)});
        std::partial_sort(boundary.begin(),boundary.begin()+k,boundary.end(),[&](int a,int b){return priority[a]>priority[b];});
        for(int j=0;j<k;j++)expand(boundary[j]);
    }
    // Lower witness is freshly reconstructed by monotone finite-horizon iteration.
    for(int i:core)nodes[i].l=0;
    std::vector<int> policy(nodes.size(),-1);
    for(int h=0;h<160;h++)for(auto it=core.rbegin();it!=core.rend();it++){
        int i=*it;
        for(int j=nodes[i].start;j<nodes[i].end;j++){
            auto [a,b,p]=edges[j]; Val v=(p*nodes[a].l+(10-p)*nodes[b].l)/10;
            if(v>nodes[i].l){nodes[i].l=v;policy[i]=j;}
        }
    }
    if(const char* filename=std::getenv("POLICY")){
        std::ofstream file(filename);assert(file.good());
        std::vector<bool> seen(nodes.size());std::vector<int> q{root};seen[root]=true;
        for(size_t n=0;n<q.size();n++){
            int i=q[n],j=policy[i];if(j<0)continue;
            int ordinal=nodes[i].start;
            actions(nodes[i].s,[&](int eid,int,State,State){
                if(ordinal++==j)file<<nodes[i].s.a<<" "<<nodes[i].s.b<<" "<<eid<<"\n";
            });
            for(int t:{edges[j].t,edges[j].v})if(!seen[t]){seen[t]=true;q.push_back(t);}
        }
    }
    if(const char* filename=std::getenv("UPPER")){
        std::ofstream file(filename,std::ios::binary);assert(file.good());
        for(int i:core)if(nodes[i].u<scale){
            uint64_t row[3]={nodes[i].s.a,nodes[i].s.b,uint64_t(nodes[i].u)};
            file.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
        assert(file.good());
    }
    Val saved=nodes[root].u;
    nodes[root].u=0;
    assert(backup(root,true)>nodes[root].u);
    nodes[root].u=saved;
    std::printf("zeroed initial supersolution entry rejected\n");
    std::printf("core %zu frontier %zu edges %zu\n",core.size(),nodes.size()-core.size()-2,edges.size());
    std::printf("%lld %lld\n",(long long)nodes[root].l,(long long)nodes[root].u);
}
