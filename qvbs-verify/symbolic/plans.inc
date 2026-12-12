// Weighted determinized search proposes complete paths in the concrete MDP.
// Replan after plausible off-path explosions, varying costs and tie breaking.
#include <random>
struct Search {State s;int prev,action,depth;double g;};
struct Choice {double key;int i;bool operator<(const Choice& b)const{return key>b.key;}};
std::mt19937 randomizer(1729);
int plans=0,found=0;
bool plan(int start,int seed,std::vector<int>& alt){
    int limit=1600+(seed%3)*1800;
    std::unordered_map<State,double,Hash> best;
    std::vector<Search> path{{nodes[start].s,-1,-1,0,0}};
    std::priority_queue<Choice> queue;queue.push({0,0});
    double weight=0.7+seed%6*.3;
    while(!queue.empty() && (int)best.size()<limit){
        int i=queue.top().i;queue.pop();auto x=path[i];
        if(goal(x.s)){
            while(path[i].prev>=0){
                int a=path[i].action; i=path[i].prev;
                int j=intern(path[i].s);expand(j);
                actions(path[i].s,[&](int act,int p,State bad,State){
                    if(act==a && p<10){int k=intern(bad);if(k>1)alt.push_back(k);}
                });
            }
            return true;
        }
        if(best[x.s]<x.g)continue;
        actions(x.s,[&](int a,int p,State bad,State good){
            double cost=1;
            if(p<10){
                bool viable=possible(bad);
                cost+=(viable?(seed%4)*.45:2+seed%7)*p;
            }
            double g=x.g+cost;
            auto [it,fresh]=best.emplace(good,g);
            if(!fresh && g>=it->second)return;
            it->second=g;
            int j=path.size();path.push_back({good,i,a,x.depth+1,g});
            double noise=(randomizer()%1000)*.0015;
            queue.push({g+weight*distance(good)+noise,j});
        });
    }
    return false;
}
void seed_plans(int root){
    for(int seed=0;seed<16;seed++){
        std::vector<int> work{root};
        std::unordered_map<int,bool> done;
        for(size_t j=0;j<work.size() && done.size()<350;j++){
            int s=work[j];if(!done.emplace(s,true).second)continue;
            plans++;if(plan(s,seed,work))found++;
        }
    }
    printf("determinized searches %d successful %d seed core %zu\n",plans,found,core.size());
}
