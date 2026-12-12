"""Pure from-scratch BRTDP + delete-relaxed dead-end solver and exact replay for exploding-blocksworld.10."""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from policy_verify import Model, holds, require
from symbolic_verify import certificate_result

STATE_HPP = r"""#include <cstdint>
#include <cstddef>
struct State { uint64_t a,b; bool operator==(const State&)const=default; };
struct Hash { size_t operator()(State s)const{return (s.a*11995408973635179863ULL)^(s.b*10150724397891781847ULL);}};
"""

PLANS_INC = r"""// Weighted determinized search proposes complete paths in the concrete MDP.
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
"""

TRIALS_INC = r"""// Bounded real-time dynamic programming trials, with periodic optimistic-core
// solves to deflate end components. Trial arithmetic only determines expansion.
void trials(int root,int budget){
    std::vector<int> visits(nodes.size()+1024),mark(visits);
    int epoch=0;
    while((int)core.size()<budget){
        solve();
        if(nodes[root].u-nodes[root].l<100000)break;
        int limit=std::min(budget,(int)core.size()*2+1024);
        int begin=core.size(),previous=begin,stalled=0;
        while((int)core.size()<limit && stalled<5000){
            epoch++;int s=root;
            std::vector<int> path;
            for(int d=0;d<140 && s>1 && nodes[s].u-nodes[s].l>100;d++){
                expand(s);
                if(nodes.size()>visits.size()){visits.resize(nodes.size()*1.2+1000);mark.resize(visits.size());}
                if(mark[s]==epoch)break;
                mark[s]=epoch;visits[s]++;
                path.push_back(s);
                Val hi=backup(s,true);nodes[s].u=hi;nodes[s].l=backup(s,false);
                double best=-1;int chosen=-1;
                for(int j=nodes[s].start;j<nodes[s].end;j++){
                    auto [a,b,p]=edges[j];
                    Val v=(p*nodes[a].u+(10-p)*nodes[b].u+9)/10;
                    if(v!=hi || v<=nodes[s].l)continue;
                    double wa=(nodes[a].u-nodes[a].l)*(p*.1);
                    double wb=(nodes[b].u-nodes[b].l)*(1.-p*.1);
                    double merit=wa/(1+visits[a])+wb/(1+visits[b]);
                    merit*=.5+double(randomizer())/randomizer.max();
                    if(mark[a]==epoch && p==10)merit=0;
                    if(merit>best){best=merit;chosen=j;}
                }
                if(chosen<0)break;
                auto [a,b,p]=edges[chosen];
                double wa=(nodes[a].u-nodes[a].l)*p,wb=(nodes[b].u-nodes[b].l)*(10-p);
                s=double(randomizer())/randomizer.max()*(wa+wb)<wa?a:b;
            }
            for(auto it=path.rbegin();it!=path.rend();it++){
                nodes[*it].u=backup(*it,true);nodes[*it].l=backup(*it,false);
            }
            if(nodes[root].u-nodes[root].l<100000)break;
            if((int)core.size()==previous)stalled++;
            else{previous=core.size();stalled=0;}
        }
        printf("trials %d expanded %zu root %.12f %.12f\n",epoch,core.size(),double(nodes[root].l)/scale,double(nodes[root].u)/scale);fflush(stdout);
        if(stalled==5000 && begin==(int)core.size())break;
    }
}
"""

BLOCKS_CPP = r"""#ifdef NDEBUG
#error "Verification requires assertion-enabled compilation"
#endif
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
    std::printf("core %zu frontier %zu edges %zu\n",core.size(),nodes.size()-core.size()-2,edges.size());
    std::printf("%lld %lld\n",(long long)nodes[root].l,(long long)nodes[root].u);
}
"""

READBLOCKS_CPP = r"""#ifdef NDEBUG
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
int main(int argc,char**argv){
    assert(argc==2);
    FILE* fp=std::fopen(argv[1],"rb");
    assert(fp!=nullptr);
    uint64_t row[3];
    while(size_t n=std::fread(row,1,sizeof(row),fp)){
        assert(n==sizeof(row));State s{row[0],row[1]};
        assert(valid(s) && !goal(s) && possible(s) && row[2]<one);
        assert(witness.emplace(s,row[2]).second);
    }
    assert(!std::ferror(fp));
    std::fclose(fp);
    for(auto [s,v]:witness)assert(supersolution(s,v));
    Val u=lookup(init);assert(witness.count(init));
    witness[init]=0;assert(!supersolution(init,0));
    std::printf("replayed %zu interior rows, zeroed initial row rejected\n%lld\n",witness.size(),(long long)u);
}
"""


def generate_row_and_heuristic_code(m: Model):
    width = [(n - 1).bit_length() for n in m.sizes]
    shift = [sum(width[:i]) for i in range(len(width))]

    def encode(pairs):
        sets = [0, 0]
        masks = [0, 0]
        for i, v in pairs:
            off = shift[i]
            hi = off >= shift[30]
            off -= shift[30] * hi
            masks[hi] |= ((1 << width[i]) - 1) << off
            sets[hi] |= v << off
        return masks, sets

    def state_lit(pairs):
        return "{" + ",".join(str(x) + "ULL" for x in encode(pairs)[1]) + "}"

    def guard_expr(pairs):
        ms, vs = encode(pairs)
        return " && ".join(f"(s.{k}&{mask}ULL)=={val}ULL" for k, mask, val in zip("ab", ms, vs) if mask) or "true"

    def update_expr(u):
        ms, vs = encode(u)
        return "State{" + ",".join(f"(s.{k}&~{mask}ULL)|{v}ULL" for k, mask, v in zip("ab", ms, vs)) + "}"

    row_code = "State init=" + state_lit(enumerate(m.init)) + ";\nbool goal(State s){return " + guard_expr(m.goal) + ";}\n"
    row_code += "template<class F> void actions(State s,F fn){\n"
    for a, (g, row) in enumerate(m.rows):
        p = int(10 * row[0][0])
        require(sum(q for q, _ in row) == 1 and Fraction(p, 10) == row[0][0] and len(row) <= 2, "stochasticity")
        row_code += f"if({guard_expr(g)}) fn({a},{p},{update_expr(row[0][1])},{update_expr(row[-1][1])});\n"
    row_code += "}\n"

    offset = [sum(m.sizes[:i]) for i in range(len(width))]

    def mask(pairs):
        b = sum(1 << (offset[i] + v) for i, v in set(pairs))
        return [int((b >> (64 * i)) % (1 << 64)) for i in range((sum(m.sizes) + 63) // 64)]

    groups = len(mask([]))
    row_code += "bool possible(State s){\n" + "uint64_t " + ",".join(f"f{i}=0" for i in range(groups)) + ";\n"
    for i, w in enumerate(width):
        k = "a" if i < 30 else "b"
        off = shift[i] - (shift[30] if i >= 30 else 0)
        for j in range(groups):
            table = [mask([(i, v)])[j] for v in range(m.sizes[i])]
            if any(table):
                row_code += (
                    " {static constexpr uint64_t tab[]={"
                    + ",".join(str(n) + "ULL" for n in table)
                    + f"}}; f{j}|=tab[(s.{k}>>{off})&{(1<<w)-1}];}}\n"
                )

    def test(pairs):
        return " && ".join(f"(f{i}&{v}ULL)=={v}ULL" for i, v in enumerate(mask(pairs)) if v)

    row_code += "for(;;){" + "".join(f"auto old{i}=f{i};" for i in range(groups)) + "\n"
    for g, row in m.rows:
        row_code += f"if({test(g)}){{" + "".join(
            f"f{i}|={v}ULL;" for i, v in enumerate(mask([u for _, us in row for u in us])) if v
        ) + "}\n"
    row_code += f"if({test(m.goal)}) return true; if(" + " && ".join(f"f{i}==old{i}" for i in range(groups)) + ")return false;} }\n"

    def field(i):
        k = "a" if i < 30 else "b"
        off = shift[i] - (shift[30] if i >= 30 else 0)
        return f"int((s.{k}>>{off})&{(1<<width[i])-1})"

    require(shift[30] <= 64 and sum(width[30:]) <= 64, "packed field overflow")
    row_code += "bool valid(State s){return true"
    for word, bits in [("a", shift[30]), ("b", sum(width[30:]))]:
        if bits < 64:
            row_code += f" && s.{word}<(1ULL<<{bits})"
    row_code += "".join(" && " + field(i) + "<" + str(n) for i, n in enumerate(m.sizes)) + ";}\n"

    # Structural distance heuristic purely from JANI action schema (proposal only; zero proof role).
    pickup = {}
    for _, row in m.rows[:100]:
        u = dict(row[0][1])
        pos = next(i for i in u if i in [21, 22, *range(34, 42)])
        clear = next(i for i in u if 23 <= i <= 32 and u[i] == 1)
        pickup[pos] = clear
    posvars = list(pickup)
    support = [[-1] * 11 for _ in posvars]
    for g, row in m.rows[:100]:
        u = dict(row[0][1])
        pos = next(i for i in u if i in pickup)
        under = next((posvars.index(j) for j, c in pickup.items() if u.get(c) == 0), -1)
        support[posvars.index(pos)][dict(g)[pos]] = under

    heur_code = row_code
    heur_code += "int distance(State s){int position[10]={" + ",".join(field(i) for i in posvars) + "};"
    heur_code += "static const int target[]={" + ",".join(str(dict(m.goal).get(i, -1)) for i in posvars) + "};"
    heur_code += "static const int support[10][11]={" + ",".join("{" + ",".join(map(str, r)) + "}" for r in support) + "};"
    heur_code += """unsigned must=0;int under[10],blocked=0;
for(int j=0;j<10;j++){
    under[j]=support[j][position[j]];
    if(target[j]>=0 && position[j]!=target[j]){
        must|=1<<j;
        int g=support[j][target[j]];
        if(g>=0)for(int b=0;b<10;b++)if(support[b][position[b]]==g)must|=1<<b;
    }
}
for(int rep=0;rep<10;rep++)for(int j=0;j<10;j++)if(under[j]>=0 && (must&(1<<under[j])))must|=1<<j;
for(int j=0;j<10;j++)if(must&(1<<j)){
    if(position[j]==0)blocked--;
    int k=under[j];
    while(k>=0){if(must&(1<<k))blocked++;k=under[k];}
}
return 4*__builtin_popcount(must)+blocked;
}
std::array<State,0> seeds{};
"""
    return row_code, heur_code


def solve_policy_exact(m: Model, policy: dict[bytes, int]) -> tuple[Fraction, list[int]]:
    kernel = {}
    for s, e in policy.items():
        m.successors(s, e)
        require(not holds(s, m.goal), "action after stopping")
        kernel[s] = [(Fraction(p), bytes(bytearray(s) if not u else bytearray(_apply(s, u)))) for p, u in m.rows[e][1]]
    ids: dict[bytes, int] = {}
    low: dict[bytes, int] = {}
    on: set[bytes] = set()
    stack: list[bytes] = []
    values: dict[bytes, Fraction] = {}
    sizes: list[int] = []
    import sys
    sys.setrecursionlimit(max(3000, len(policy) + 200))

    def visit(s: bytes) -> None:
        ids[s] = low[s] = len(ids)
        stack.append(s)
        on.add(s)
        for _, t in kernel[s]:
            if t not in kernel:
                continue
            if t not in ids:
                visit(t)
                low[s] = min(low[s], low[t])
            elif t in on:
                low[s] = min(low[s], ids[t])
        if low[s] != ids[s]:
            return
        group = []
        while True:
            t = stack.pop()
            on.remove(t)
            group.append(t)
            if t == s:
                break
        loc = {t: i for i, t in enumerate(group)}
        n = len(group)
        sizes.append(n)
        if all(t in loc for v in group for _, t in kernel[v]):
            values.update(dict.fromkeys(group, Fraction(0)))
            return
        mat = [[Fraction(i == j) for j in range(n)] + [Fraction(0)] for i in range(n)]
        for i, v in enumerate(group):
            for p, t in kernel[v]:
                if t in loc:
                    mat[i][loc[t]] -= p
                else:
                    mat[i][-1] += p * (values[t] if t in kernel else int(holds(t, m.goal)))
        for j in range(n):
            piv = next(i for i in range(j, n) if mat[i][j])
            mat[j], mat[piv] = mat[piv], mat[j]
            row = mat[j] = [v / mat[j][j] for v in mat[j]]
            for i in range(n):
                if i != j and mat[i][j]:
                    a = mat[i][j]
                    mat[i] = [v - a * w for v, w in zip(mat[i], row)]
        for i, v in enumerate(group):
            values[v] = mat[i][-1]

    visit(m.init)
    for s, v in values.items():
        require(0 <= v <= 1 and v == sum(p * (values[t] if t in kernel else int(holds(t, m.goal))) for p, t in kernel[s]),
                "false policy equation")
    return values[m.init], sizes


def _apply(s: bytes, updates):
    t = bytearray(s)
    for i, v in updates:
        t[i] = v
    return t


def certify(path: str | Path, budget: int = 3_000_000) -> dict:
    start = perf_counter()
    path = Path(path)
    m = Model(path)
    row_code, heur_code = generate_row_and_heuristic_code(m)

    with TemporaryDirectory(prefix="ebw_") as tmp:
        td = Path(tmp)
        (td / "state.hpp").write_text(STATE_HPP)
        (td / "plans.inc").write_text(PLANS_INC)
        (td / "trials.inc").write_text(TRIALS_INC)
        (td / "block_rows.inc").write_text(row_code)
        (td / "blocks.inc").write_text(heur_code)
        (td / "blocks.cpp").write_text(BLOCKS_CPP)
        (td / "readblocks.cpp").write_text(READBLOCKS_CPP)

        env = dict(os.environ, TMPDIR=tmp, PLANS="1", TRIALS="1",
                   POLICY=str(td / "exploding.policy"), UPPER=str(td / "exploding.upper.raw"))
        blocks_exe = td / "blocks-scan"
        read_exe = td / "read-blocks"
        subprocess.run(["g++", "-O3", "-std=c++20", str(td / "blocks.cpp"), "-o", str(blocks_exe)],
                       check=True, env=env)
        subprocess.run(["g++", "-O3", "-std=c++20", str(td / "readblocks.cpp"), "-o", str(read_exe)],
                       check=True, env=env)

        t_solve0 = perf_counter()
        synth_out = subprocess.check_output([str(blocks_exe), str(budget)], text=True, env=env)
        t_synth = perf_counter() - t_solve0

        core_states = None
        edges_cnt = None
        for line in synth_out.splitlines():
            if line.startswith("core "):
                parts = line.split()
                core_states = int(parts[1])
                edges_cnt = int(parts[5])

        t_ver0 = perf_counter()
        upper_out = subprocess.check_output([str(read_exe), str(td / "exploding.upper.raw")], text=True, env=env)
        upper = Fraction(int(upper_out.splitlines()[-1]), 10**12)
        interior_rows = int(upper_out.splitlines()[0].split()[1])

        widths = [(n - 1).bit_length() for n in m.sizes]

        def unpack(a: int, b: int) -> bytes:
            out = []
            for bits, wslice in [(a, widths[:30]), (b, widths[30:])]:
                for k in wslice:
                    out.append(bits % (1 << k))
                    bits >>= k
                require(not bits, "extra state bits")
            return bytes(out)

        policy: dict[bytes, int] = {}
        for line in (td / "exploding.policy").read_text().splitlines():
            a, b, e = map(int, line.split())
            s = unpack(a, b)
            require(s not in policy, "duplicate state")
            policy[s] = e

        lower, cc_sizes = solve_policy_exact(m, policy)
        require(lower == upper, f"positive optimality gap: {lower} vs {upper}")

        # Adversarial negative control on exact policy verifier: disable initial action.
        bad_policy = dict(policy)
        bad_policy[m.init] = -1
        try:
            solve_policy_exact(m, bad_policy)
        except ValueError:
            pass
        else:
            raise RuntimeError("disabled initial action was accepted")
        t_verify = perf_counter() - t_ver0

    lo = float(lower)
    if Fraction.from_float(lo) > lower:
        lo = math.nextafter(lo, -math.inf)
    hi = float(upper)
    if Fraction.from_float(hi) < upper:
        hi = math.nextafter(hi, math.inf)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return certificate_result(
        "brtdp_delete_relaxed_exact_policy_and_supersolution",
        start,
        dict(
            pure_from_scratch=True,
            core_states=core_states,
            interior_supersolution_rows=interior_rows,
            policy_rows=len(policy),
            scc_count=len(cc_sizes),
            largest_scc=max(cc_sizes),
            exact_value=f"{lower.numerator}/{lower.denominator}",
            t_synth_s=round(t_synth, 4),
            t_replay_verify_s=round(t_verify, 4),
        ),
        states=core_states,
        transitions=edges_cnt,
        L=lo,
        U=hi,
        gap=hi - lo,
        exact_ratio=f"{lower.numerator}/{lower.denominator}",
        t_solve_s=round(t_synth, 4),
        mem_mb=rss_mb,
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    p = Path(__file__).resolve().parent / "cache/mdp/exploding-blocksworld/exploding-blocksworld.10.jani"
    res = certify(p)
    print(json.dumps(res, indent=2))
