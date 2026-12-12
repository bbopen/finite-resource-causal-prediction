"""Exact generator inequality with a separate y,z polynomial at each low x."""
import sys,json,math,itertools
from p53 import (F,D,require,indices,mon,plus,mul,shift,generator,rates,steps,
                 ZERO,den,transform,cells,arrays)
from functools import lru_cache
def specs(d,k):
    return [(-1,i) for i in indices(d)]+[(x,(0,j,l)) for x in range(k+1)
        for j in range(d-1) for l in range(d-1-j)]
def restrict(p,x):
    if x is None:return p
    r={}
    for (i,j,k),v in p.items():
        key=(0,j,k)
        r[key]=r.get(key,0)+v*F(x,50)**i
    return {key:v for key,v in r.items() if v}
@lru_cache(None)
def col(layer,ind,x):
    if layer==-1:return restrict(generator(mon(*ind)),x)
    if x is None or abs(x-layer)>1:return {}
    b=mon(*ind)
    r={}
    for step,rate in zip(steps,rates):
        diff=shift(b,step) if x+step[0]==layer else {}
        if x==layer:diff=plus(diff,b,-1)
        r=plus(r,mul(diff,rate))
    return restrict(r,x)
def penalty(tag,domain):
    if not tag.endswith('t'):return F(0)
    return F(1,4) if any(c[0]>=140 for c in domain) else F(0)
def grids(k,tag):
    tag=tag.rstrip('t')
    knots={'s':[20,50,100,170],'m':[10,25,40,60,80,105,140,200],
           'l':[5,12,20,30,40,50,60,70,80,95,110,135,165,210,280]}[tag]
    return [(i,i) for i in range(k+2)]+cells([k+2]+[v for v in knots if v>k+2]),cells([0]+knots)
def slab(d,k,dom):
    x=dom[0] if dom[0]==dom[1] else None
    pol=[col(i,t,x) for i,t in specs(d,k)]+[restrict(plus({},den,-1),x)]
    degree=tuple(max(t[j] for p in pol for t in p) for j in range(3))
    return pol,degree
def transform_poly(p,domain,degree):
    for j,(n,c) in enumerate(zip(degree,domain)):
        ts=transform(n,c); q={}
        for t,v in p.items():
            for i,row in enumerate(ts):
                if row[t[j]]:
                    key=t[:j]+(i,)+t[j+1:]
                    q[key]=q.get(key,0)+row[t[j]]*v
        p={t:v for t,v in q.items() if v}
    return p
def replay(w):
    d,k,tag,sign=w['d'],w['k'],w['grid'],w['sign']
    xs,yz=grids(k,tag); count=0
    for xc in xs:
        ps,degree=slab(d,k,xc)
        p=plus({},ps[-1],-F(w['g']))
        for q,v in zip(ps[:-1],w['h'],strict=True):p=plus(p,q,-F(v))
        if xc==(0,0):p=plus(p,restrict(den,0),-sign)
        for y,z in itertools.product(yz,repeat=2):
            domain=(xc,y,z)
            sub=plus(p,restrict(den,xc[0] if xc[0]==xc[1] else None),-penalty(tag,domain))
            q=transform_poly(sub,domain,degree)
            require(all(v>=0 for v in q.values()),f"failed residual at {(xc,y,z)}")
            count+=len(q)
    return count
def fit(d,k,tag,sign,path):
    import numpy as np
    from scipy.optimize import linprog
    xs,yz=grids(k,tag)
    # Each slab stores only its nonzero columns; score all constraints by BLAS.
    parts=[]; tot=0
    for xc in xs:
        ps,degree=slab(d,k,xc)
        ids=np.array([i for i,p in enumerate(ps) if p])
        arr=arrays([ps[i] for i in ids],None,degree)
        local=[];rhs=[]
        for y,z in itertools.product(yz,repeat=2):
            domain=xc,y,z
            ts=[np.asarray(transform(n,c),dtype=float) for c,n in zip(domain,degree)]
            a=np.einsum('ai,bj,ck,ijkm->abcm',*ts,arr,optimize=True).reshape(-1,len(ids))
            r=a[:,-1]*(float(penalty(tag,domain))+(sign if xc==(0,0) else 0))
            norm=np.abs(a).max(axis=1)
            s=norm>0
            local.append(a[s]/norm[s,None]);rhs.append(r[s]/norm[s])
        aa=np.concatenate(local);rr=np.concatenate(rhs)
        parts.append((ids,aa,rr));tot+=len(rr)
    nv=len(ps);active=[set() for _ in parts]
    h=np.zeros(nv);h[-1]=-2
    margin=1e-9
    for it in range(350):
        fresh=0
        for rows,(ids,a,r) in zip(active,parts):
            res=a@h[ids]-r+margin
            ii=np.flatnonzero(res>2e-11)
            count=min(60,len(ii))
            if count:
                sel=ii[np.argpartition(res[ii],-count)[-count:]]
                old=len(rows); rows.update(map(int,sel));fresh+=len(rows)-old
        if not fresh:break
        all_a=[];all_r=[]
        for rows,(ids,a,r) in zip(active,parts):
            sel=list(rows)
            v=np.zeros((len(sel),nv));v[:,ids]=a[sel];all_a.append(v);all_r.append(r[sel]-margin)
        lp=linprog([0]*(nv-1)+[1],A_ub=np.vstack(all_a),b_ub=np.concatenate(all_r),
                   bounds=[(-1e4,1e4)]*(nv-1)+[(-1,2)],method='highs',
                   options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        require(lp.success,lp.message);h=lp.x
    w=dict(d=d,k=k,grid=tag,sign=sign,g=str(F(str(h[-1]))+F(1,10**6)),
           h=[str(F(str(v))) for v in h[:-1]])
    print("exchange iterations",it,"active",sum(map(len,active)),"rows",tot,"vars",nv,"proposed",w['g'],flush=True)
    replay(w)
    path.write_text(json.dumps(w))
if __name__=='__main__':
    cmd,d,k,tag,sign=sys.argv[1:];d,k,sign=int(d),int(k),int(sign)
    path=D/f'layers-{d}-{k}-{tag}-{sign}.json'
    if cmd=='fit':fit(d,k,tag,sign,path)
    w=json.loads(path.read_text())
    require((w['d'],w['k'],w['grid'],w['sign'])==(d,k,tag,sign) and sign in (-1,1),"wrong witness")
    print("verified",replay(w),"coefficients","bound",w['g'],flush=True)
    w['g']='-2'
    try:replay(w)
    except ValueError:print("false bound rejected")
    else:raise RuntimeError("corruption accepted")
