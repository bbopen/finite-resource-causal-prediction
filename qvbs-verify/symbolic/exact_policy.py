"""Independent Fraction replay of a concrete policy, using original JANI rows."""
from pathlib import Path
from fractions import Fraction as F
import sys
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from policy_verify import Model,holds,apply,require
def solve(m,policy):
    kernel={}
    for s,e in policy.items():
        m.successors(s,e)
        require(not holds(s,m.goal),'action after stopping')
        kernel[s]=[(F(p),apply(s,u)) for p,u in m.rows[e][1]]
    # Tarjan components are emitted after their external successors.
    ids={};low={};on=set();stack=[];values={};sizes=[]
    sys.setrecursionlimit(max(2000,len(policy)+100))
    def visit(s):
        ids[s]=low[s]=len(ids);stack.append(s);on.add(s)
        for p,t in kernel[s]:
            if t not in kernel:continue
            if t not in ids:
                visit(t);low[s]=min(low[s],low[t])
            elif t in on:low[s]=min(low[s],ids[t])
        if low[s]!=ids[s]:return
        group=[]
        while True:
            t=stack.pop();on.remove(t);group.append(t)
            if t==s:break
        loc={t:i for i,t in enumerate(group)}
        n=len(group);sizes.append(n)
        if all(t in loc for v in group for p,t in kernel[v]):
            values.update(dict.fromkeys(group,F(0)));return
        mat=[[F(i==j) for j in range(n)]+[F(0)] for i in range(n)]
        for i,v in enumerate(group):
            for p,t in kernel[v]:
                if t in loc:mat[i][loc[t]]-=p
                else:mat[i][-1]+=p*(values[t] if t in kernel else holds(t,m.goal))
        for j in range(n):
            piv=next(i for i in range(j,n) if mat[i][j])
            mat[j],mat[piv]=mat[piv],mat[j]
            row=mat[j]=[v/mat[j][j] for v in mat[j]]
            for i in range(n):
                if i!=j and mat[i][j]:
                    a=mat[i][j];mat[i]=[v-a*w for v,w in zip(mat[i],row)]
        for i,v in enumerate(group):values[v]=mat[i][-1]
    visit(m.init)
    for s,v in values.items():
        require(0<=v<=1 and v==sum(p*(values[t] if t in kernel else holds(t,m.goal)) for p,t in kernel[s]),"false policy equation")
    return values[m.init],sizes
m=Model(D.parent/'cache/mdp/exploding-blocksworld/exploding-blocksworld.10.jani')
def unpack(a,b):
    w=[(n-1).bit_length() for n in m.sizes]
    def coords(bits,widths):
        for k in widths:
            yield bits%(1<<k);bits>>=k
        require(not bits,"extra state bits")
    return bytes([*coords(a,w[:30]),*coords(b,w[30:])])
policy={}
for line in (D/'exploding.policy').read_text().splitlines():
    a,b,e=map(int,line.split());s=unpack(a,b)
    require(s not in policy,'duplicate state');policy[s]=e
v,cc=solve(m,policy)
print("policy rows",len(policy),"components",len(cc),"largest",max(cc),"exact lower",v)
policy[m.init]=-1
try:solve(m,policy)
except ValueError:print("disabled initial action rejected")
else:raise RuntimeError("bad witness accepted")
