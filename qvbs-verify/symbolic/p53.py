"""Check a global polynomial generator inequality on tensor product cells.

In normalized coordinates X=x/50 etc., positive denominators are cleared.
Finite intervals use Bernstein coefficients, infinite intervals Taylor
coefficients at the finite endpoint. No optimization library in replay.
"""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
import sys,json,itertools,math
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent))
from stationary_verify import check as check_model
from symbolic_verify import require
check_model(json.loads((D.parent/'cache/ctmc/p53/p53.jani').read_text(),parse_float=F))
ZERO=(0,0,0)
def poly(*terms):return {k:v for k,v in terms if v}
def mon(i,j,k):return {(i,j,k):1}
def plus(a,b,m=1):
    out=a.copy()
    for k,v in b.items():out[k]=out.get(k,0)+m*v
    return {k:v for k,v in out.items() if v}
def mul(a,b):
    out=defaultdict(F)
    for k,v in a.items():
        for t,w in b.items():out[tuple(x+y for x,y in zip(k,t))]+=v*w
    return dict(out)
def shift(a,step):
    out=defaultdict(F)
    for k,v in a.items():
        for t in itertools.product(*(range(n+1) if h else [n] for n,h in zip(k,step))):
            c=v
            for n,i,h in zip(k,t,step):c*=math.comb(n,i)*F(h,50)**(n-i)
            out[t]+=c
    return dict(out)
den={ZERO:F(1,100),(1,0,0):50}
rates=[mul(den,{ZERO:90}),plus(mul(den,{(1,0,0):F(1,10)}),{(1,0,1):4250}),mul(den,{(1,0,0):55}),mul(den,{(0,1,0):F(93,2)}),mul(den,{(0,0,1):48})]
steps=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,1),(0,0,-1)]
def generator(base):
    res={}
    for rate,step in zip(rates,steps):
        res=plus(res,mul(rate,plus(shift(base,step),base,-1)))
    return res

def cells(breaks):
    return list(zip(breaks,breaks[1:]+[None]))
def grid(tag):
    # Each axis includes a semi-infinite last cell.
    k={'a':[50,150], 'b':[20,50,90,150], 'c':[10,30,50,75,100,150,220]}[tag]
    return [[(0,0)]+cells([1]+k),cells([0]+k),cells([0]+k)]
@lru_cache(None)
def transform(n,domain):
    a,b=domain
    a=F(a,50)
    if b is not None:b=F(b,50)
    def coefficient(i,j):
        if a==b:return a**j
        if b is None:return math.comb(j,i)*a**(j-i) if i<=j else 0
        return sum(F(math.comb(j,k)*math.comb(i,k),math.comb(n,k))*a**(j-k)*(b-a)**k for k in range(min(i,j)+1))
    return [[coefficient(i,j) for j in range(n+1)] for i in range(1 if a==b else n+1)]
def indices(d):
    return [k for k in itertools.product(range(d+1),repeat=3) if 0<sum(k)<=d]
def arrays(polys,domain,degrees):
    import numpy as np
    ary=np.zeros(tuple(n+1 for n in degrees)+(len(polys),))
    for l,p in enumerate(polys):
        for k,v in p.items():ary[k+(l,)]=float(v)
    return ary

def reward(kind):
    return {'zero':den,'z':mul(den,mon(0,0,1)),'x2':mul(den,mon(2,0,0)),'z2':mul(den,mon(0,0,2))}[kind]
def synth(d,tag,sign,path,kind):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix,vstack
    basis=indices(d)
    polys=[generator(mon(*k)) for k in basis]+[plus({},den,-1),reward(kind)]
    degrees=tuple(max(k[j] for p in polys for k in p) for j in range(3))
    arr=arrays(polys,None,degrees)
    blocks=[];rhs=[]
    for domain in itertools.product(*grid(tag)):
        ts=[np.array(transform(n,c),dtype=float) for n,c in zip(degrees,domain)]
        block=np.einsum('ai,bj,ck,ijkl->abcl',*ts,arr,optimize=True).reshape(-1,len(polys))
        a=block[:,:-1]
        r=-block[:,-1]*(sign if kind!='zero' or domain[0]==(0,0) else 0)
        norm=np.maximum(abs(a).max(axis=1),abs(r))
        sel=norm>0
        blocks.append(csr_matrix(a[sel]/norm[sel,None]))
        # Interior margin allows rational decimal rounding of the proposal.
        rhs.extend(r[sel]/norm[sel]-1e-8)
    A=vstack(blocks)
    lp=linprog([0]*len(basis)+[1],A_ub=A,b_ub=rhs,bounds=(None,None),method='highs',
               options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    print("LP",d,tag,sign,A.shape,A.nnz,lp.message,flush=True)
    require(lp.success,"no feasible proposal")
    w=dict(kind=kind,d=d,tag=tag,sign=sign,h=[str(F(str(v))) for v in lp.x[:-1]],g=str(F(str(lp.x[-1]))+F(1,10**7)))
    verify(w)
    path.write_text(json.dumps(w))
def verify(w):
    h={k:F(v) for k,v in zip(indices(w['d']),w['h'],strict=True)}
    base=plus(mul(den,{ZERO:F(w['g'])}),generator(h),-1)
    kind=w.get('kind','zero')
    neg=plus(base,reward(kind),-w['sign'])
    checks=0
    for domain in itertools.product(*grid(w['tag'])):
        p=neg if kind!='zero' or domain[0]==(0,0) else base
        # Transform one axis at a time; keep the result sparse.
        for j,c in enumerate(domain):
            n=max((k[j] for k in p),default=0)
            ts=transform(n,c)
            q=defaultdict(F)
            for k,v in p.items():
                for i,row in enumerate(ts):
                    if row[k[j]]:q[k[:j]+(i,)+k[j+1:]]+=row[k[j]]*v
            p={k:v for k,v in q.items() if v}
        require(all(v>=0 for v in p.values()),f"negative coefficient on {domain}")
        checks+=len(p)
    return checks
if __name__=='__main__':
    cmd,d,tag,sign,*rest=sys.argv[1:]
    kind=rest[0] if rest else 'zero'
    d,sign=int(d),int(sign)
    require(sign in (-1,1),"reward sign")
    path=D/('p53-'+(kind+'-' if rest else '')+f'{d}{tag}-{sign}.json')
    if cmd=='fit':synth(d,tag,sign,path,kind)
    w=json.loads(path.read_text())
    require(w.get('kind','zero')==kind,'reward mismatch')
    require((w['d'],w['tag'],w['sign'])==(d,tag,sign),"witness identity")
    print("verified",verify(w),"coefficients",sign,"bound",w['g'],flush=True)
    w['g']='-2'
    try:verify(w)
    except ValueError:print("rejected false bound")
    else:raise RuntimeError("bad witness accepted")
