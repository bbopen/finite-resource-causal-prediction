"""Bias is a sum of univariate piecewise linear splines. Variables are slopes."""
from p53 import D,F,require
from bisect import bisect_right
from itertools import product
import sys,json
def knots(tag):
    levels=[0,1,2,4,8,16,32,48,64,96,128,192,256,512,1024,4096,16000,64000]
    return levels if tag=='fine' else levels[::2]+levels[-1:]
def slopes(t,k):
    return bisect_right(k,t)-1
def endpoints(k):
    return sorted(set([0]+[max(0,x+d) for x in k for d in [-1,0,1]]))
def fit(tag,path):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    k=knots(tag); n=len(k); pts=endpoints(k)
    # At fixed x, the y and z pieces are independent except y*h_z'(z).
    # At fixed y,z residual has form a+b*x+c*x/(x+.01). For each
    # x-segment take both endpoint saturations and both linear endpoints.
    active=set()
    def row(x,y,z,q,axis=-1):
        vals={}
        def term(i,dx):vals[i]=vals.get(i,0)+dx
        xx,yy,zz=(x,y,z) if axis<0 else (int(axis==0),int(axis==1),int(axis==2))
        term(slopes(x,k),90*(axis<0))
        if x:term(slopes(x-1,k),-(.002*xx+1.7*q*zz))
        term(n+slopes(y,k),1.1*xx)
        if y:term(n+slopes(y-1,k),-.93*yy)
        term(2*n+slopes(z,k),.93*yy)
        if z:term(2*n+slopes(z-1,k),-.96*zz)
        term(3*n,-int(axis<0))
        return vals
    # Constraint generation over exact rectangular outer cells via vectorized oracle.
    mesh=np.array(list(product(pts,repeat=3)),dtype=int).T
    X,Y,Z=mesh
    idx=lambda a:np.maximum(0,np.searchsorted(k,a,side='right')-1)
    def q_choices(x):
        if x in k:return [F(100*x,100*x+1)]*2
        i=slopes(x,k);a=k[i]+1;b=k[i+1]-1 if i+1<n else None
        return [F(100*a,100*a+1),F(100*b,100*b+1) if b is not None else F(1)]
    QS=np.array([[float(q_choices(i)[j]) for i in pts] for j in range(2)])
    qs=QS[:,np.searchsorted(pts,X)]
    def violations(h):
        g=h[-1]; Q=[]
        for qi,q in enumerate(qs):
            A=-.002*h[idx(X-1)]*(X>0)+1.1*h[n+idx(Y)]
            B=.93*(h[2*n+idx(Z)]-h[n+idx(Y-1)]*(Y>0))
            C=-1.7*q*h[idx(X-1)]*(X>0)-.96*h[2*n+idx(Z-1)]*(Z>0)
            residual=A*X+B*Y+C*Z+(X==0)+90*h[idx(X)]-g
            for axis,r in [(-1,residual),(0,np.where(X==pts[-1],A,-1)),(1,np.where(Y==pts[-1],B,-1)),(2,np.where(Z==pts[-1],C,-1))]:
                ii=np.flatnonzero(r>1e-11)
                if len(ii):
                    ii=ii[np.argsort(-r[ii])[:512]]
                    Q.extend((int(X[i]),int(Y[i]),int(Z[i]),qi,axis) for i in ii)
        return Q
    # Seed with a known global upper and its binding rows.
    h=np.zeros(3*n+1);h[-1]=-1
    for iteration in range(200):
        Q=violations(h)
        if not set(Q)-active:break
        active.update(Q)
        rows=[];cols=[];vals=[];rhs=[]
        for j,(x,y,z,qi,axis) in enumerate(sorted(active)):
            for i,v in row(x,y,z,float(q_choices(x)[qi]),axis).items():
                rows.append(j);cols.append(i);vals.append(v)
            rhs.append(-int(x==0 and axis<0)-(1e-9 if axis>=0 else 1e-8))
        A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),3*n+1)).tocsr()
        lp=linprog([0]*(3*n)+[1],A_ub=A,b_ub=rhs,bounds=[(-2,2)]*(3*n)+[(0,2)],method='highs',options={'primal_feasibility_tolerance':1e-10})
        require(lp.success,lp.message);h=lp.x
    path.write_text(json.dumps(dict(k=k,h=[str(F(str(v))) for v in h[:-1]],g=str(F(str(h[-1]))+F(1,10**6)))))
    print("exchange",iteration,len(active),flush=True)
def check(w):
    k=w['k'];n=len(k);h=[F(v) for v in w['h']];g=F(w['g'])
    # All quantities below use exact rationals. Maximize over y first.
    pts=endpoints(k)
    def slope(dim,x):return h[n*dim+slopes(x,k)] if x>=0 else 0
    def spans(t):
        if t in k:return [t,t]
        i=slopes(t,k)
        return [k[i]+1,k[i+1]-1 if i+1<n else None]
    for x,z in product(pts,repeat=2):
        for a in spans(x):
            q=F(100*a,100*a+1) if a is not None else F(1)
            C=-F('1.7')*q*slope(0,x-1)-F('.96')*slope(2,z-1)
            if z==pts[-1]:require(C<=0,"z ray")
            for y in pts:
                A=-F('.002')*slope(0,x-1)+F('1.1')*slope(1,y)
                B=F('.93')*(slope(2,z)-slope(1,y-1))
                if x==pts[-1]:require(A<=0,"x ray")
                if y==pts[-1]:require(B<=0,"y ray")
                require((x==0)+90*slope(0,x)+A*x+B*y+C*z<=g,"finite vertex")
    return g
if __name__=='__main__':
    cmd,tag=sys.argv[1:]
    path=D/f'separable-{tag}.json'
    if cmd=='fit':fit(tag,path)
    w=json.loads(path.read_text());print("verified",check(w))
    w['g']='0'
    try:check(w)
    except ValueError:print("corrupted upper rejected")
    else:raise RuntimeError("bad witness accepted")
