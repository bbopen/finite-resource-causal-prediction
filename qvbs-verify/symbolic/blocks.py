"""Search for lower and upper reachability witnesses. See replay_blocks.py for replay."""
from block_rows import (code, field, state, D, F, require, m, os, sys, json, gzip, subprocess)
# Decode support identities for a proposal heuristic from pickup effects.
pickup={}
for g,row in m.rows[:100]:
    u=dict(row[0][1])
    pos=next(i for i in u if i in [21,22,*range(34,42)])
    clear=next(i for i in u if 23<=i<=32 and u[i]==1)
    pickup[pos]=clear
posvars=list(pickup)
support=[[-1]*11 for i in posvars]
for g,row in m.rows[:100]:
    u=dict(row[0][1]);pos=next(i for i in u if i in pickup)
    under=next((posvars.index(j) for j,c in pickup.items() if u.get(c)==0),-1)
    support[posvars.index(pos)][dict(g)[pos]]=under
code+='int distance(State s){int position[10]={'+','.join(field(i) for i in posvars)+'};'
code+='static const int target[]={'+','.join(str(dict(m.goal).get(i,-1)) for i in posvars)+'};'
code+='static const int support[10][11]={'+','.join('{'+','.join(map(str,r))+'}' for r in support)+'};'
code+='''unsigned must=0;int under[10],blocked=0;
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
}\n'''
rows=json.load(gzip.open(D.parent/'policy_witnesses/exploding-blocksworld.10.partial.json.gz'))
code+='State seeds[]={'+','.join(state(enumerate(bytes.fromhex(s))) for s,a in rows)+'};\n'
(D/'blocks.inc').write_text(code)
if __name__=='__main__':
    os.environ['TMPDIR']=str(D)
    subprocess.run(['g++','-O3','-std=c++20',str(D/'blocks.cpp'),'-o',str(D/'blocks-scan')],check=True)
    for n in sys.argv[1:] or ['10000','100000','500000']:
        line=subprocess.check_output([D/'blocks-scan',n],text=True)
        print(line,flush=True,end='')
        l,u=map(int,line.splitlines()[-1].split())
        def check(w):
            require(w==[F(l,10**12),F(u,10**12)],"wrong enclosure")
        exact=[F(l,10**12),F(u,10**12)]
        check(exact)
        try:check([exact[0],exact[1]-F(1,10**12)])
        except ValueError: print("rejected corrupted upper; exact",*exact,flush=True)
        else:raise RuntimeError("bad bound accepted")
