"""Independently replay a single-truck policy on the original competition domain."""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
from collections import defaultdict,deque
from fractions import Fraction as F
from pathlib import Path
import re,hashlib,json
D=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sexpr(txt):
    st=[];root=[]
    for tok in re.findall(r'\(|\)|[^\s()]+',re.sub(r';[^\n]*','',txt)):
        if tok=='(':
            item=[];(st[-1] if st else root).append(item);st.append(item)
        elif tok==')':st.pop()
        else:st[-1].append(tok)
    require(not st and len(root)==1,'bad PPDDL syntax');return root[0]
def verify(policy,ranks,kernel,start,isgoal):
    require(start in ranks,'missing initial')
    for s,r in ranks.items():
        row=kernel(s,policy[s])
        require(sum(row.values())==1 and min(row.values())>0 and row.keys()<=ranks.keys(),'open policy')
        require((r==0 if isgoal(s) else r>0 and any(ranks[t]<r for t in row)),'rank violation')
def original(entry):
    domain,problem=[D/p for p in entry['original-file']]
    require(hashlib.sha256(domain.read_bytes()).hexdigest()=='3d2a8daa10c3e5fe95868781fde8f9aed78f2c51deeb4c783fdd14fb85c03c26','unexpected action definitions')
    model=sexpr(domain.read_text())
    drive=next(s for s in model if isinstance(s,list) and s[:2]==[':action','drive-truck'])
    dist=drive[-1][-1]
    require(dist[0]=='probabilistic' and dist[2][0]=='probabilistic','drive nesting')
    intended=F(dist[3]);wrong=[F(dist[1])*F(v) for v in dist[2][1::2]]
    require([intended,*wrong]==[F(4,5)]+[F(1,15)]*3,'drive weights')
    prob=sexpr(problem.read_text())
    init=next(s[1:] for s in prob if s[0]==':init')
    goal=next(s[1][1:] for s in prob if s[0]==':goal')
    data=lambda key:{x:y for tag,x,y in init if tag==key}
    boxes=sorted(data('box-at-city'));dest=data('destination')
    require(set(map(tuple,goal))=={('box-at-city',b,dest[b]) for b in boxes},'destinations differ')
    start=(data('truck-at-city')['truck0'],tuple(data('box-at-city')[b] for b in boxes))
    roads=defaultdict(list)
    for tag,x,y in init:
        if tag=='can-drive':roads[x].append(y)
    alternatives=[data('wrong-drive'+str(j)) for j in range(1,4)]
    def kernel(s,a):
        city,loc=s;kind,arg=a;out=defaultdict(F)
        if kind=='drive':
            require(arg in roads[city],'illegal road')
            out[arg,loc]+=intended
            for w,p in zip(alternatives,wrong):out[w[city],loc]+=p
        else:
            require(kind in ('load','unload'),'unknown action')
            t=list(loc)
            if kind=='load':
                require(loc[arg]==city and dest[boxes[arg]]!=city,'illegal load');t[arg]='cargo'
            else:
                require(loc[arg]=='cargo','illegal unload');t[arg]=city
            out[city,tuple(t)]=F(1)
        return out
    # Shortest intended drive route for each city pair.
    move={}
    for t in roads:
        fringe=deque([t]);seen={t}
        while fringe:
            y=fringe.popleft()
            for x,adj in roads.items():
                if y in adj and x not in seen:
                    move[x,t]=y;fringe.append(x);seen.add(x)
        require(seen==roads.keys(),'disconnected road graph')
    targets=tuple(dest[b] for b in boxes)
    done=lambda s:s[1]==targets
    seen={start};queue=[start];policy={};parents=defaultdict(set)
    for s in queue:
        c,loc=s
        if done(s):a=('drive',roads[c][0])
        else:
            j=next(i for i,x in enumerate(loc) if x!=targets[i])
            target=targets[j] if loc[j]=='cargo' else loc[j]
            a=('drive',move[c,target]) if c!=target else (('unload',j) if loc[j]=='cargo' else ('load',j))
        policy[s]=a
        for t in kernel(s,a):
            parents[t].add(s)
            if t not in seen:seen.add(t);queue.append(t)
    fringe=deque(s for s in seen if done(s));ranks=dict.fromkeys(fringe,0)
    while fringe:
        s=fringe.popleft()
        for t in parents[s]-ranks.keys():ranks[t]=ranks[s]+1;fringe.append(t)
    verify(policy,ranks,kernel,start,done)
    ranks[start]=0
    try:verify(policy,ranks,kernel,start,done)
    except ValueError:pass
    else:raise RuntimeError("corrupt PPDDL policy accepted")
    print(entry['file'],'PPDDL states',len(policy),'Pmax=1; false rank rejected')
if __name__=='__main__':
    for e in json.loads((D.parent/'cache/mdp/boxworld/index.json').read_text())['files']:
        if e['file'] in ('boxworld.10-5.jani','boxworld.20-20.jani'):original(e)
