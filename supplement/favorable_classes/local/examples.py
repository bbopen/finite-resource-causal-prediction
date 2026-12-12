"""Exact rational audits for a switching nonlinear space-time stencil and a screened rod.

The public forcing functions stand in for random-access independent input cells.
No analytical compression of the benchmark loads is assumed by either theorem.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

HALF=F(1,2)

def horizon(eps, budget=2):
    h=0
    while budget*HALF**h>eps:
        h+=1
    return h

def control(i,t):
    return F(((317*i+383*t+41*(i^t))%113)-56,56)

def field_input(x,y,t):
    return control(x*1351+y,t)

def nonlinear(n,T,eps):
    hood=((0,0),(1,0),(-1,0),(0,1),(0,-1))
    @lru_cache(None)
    def edge(x,y,t,j,z):
        a=F(1,20)
        c=F((13*x+19*y+7*t+11*j)%6,100)
        width=F(1+((x+3*y+t+j)%5),10)
        return a*z+c*min(width,max(-width,z))
    def update(x,y,t,old):
        return field_input(x,y,t)+sum(edge(x,y,t,j,old[((x+dx)%n,(y+dy)%n)])
                                      for j,(dx,dy) in enumerate(hood))
    target=(n//2,n//2)
    all_sites=list(product(range(n),repeat=2))
    physical=dict.fromkeys(all_sites,F(0))
    for t in range(T):
        physical={s:update(*s,t,physical) for s in all_sites}
    h=min(horizon(eps),T)
    layers=[[target]]
    for _ in range(h):
        layers.append({((x+dx)%n,(y+dy)%n) for x,y in layers[-1] for dx,dy in hood})
    short=dict.fromkeys(layers[h],F(0))
    for k in range(h-1,-1,-1):
        short={s:update(*s,T-1-k,short) for s in layers[k]}
    error=abs(short[target]-physical[target])
    bound=2*HALF**h if h<T else F(0)
    assert error<=bound<=eps
    return dict(grid_side=n,time=T,horizon=h,epsilon=str(eps),
                full_updates=n*n*T,cone_updates=sum(len(layer) for layer in layers[:h]),
                actual_difference=str(error),actual_difference_decimal=float(error),certified_bound=str(bound))

def bond(i,n):
    return F(2+(11*(i%n)+33)%3,32)

def tridiag(diagonal, off, rhs):
    pivots=list(diagonal); y=list(rhs)
    for k in range(1,len(rhs)):
        a=off[k-1]/pivots[k-1]
        pivots[k]-=a*off[k-1]
        y[k]-=a*y[k-1]
    x=[F(0)]*len(rhs)
    for k in range(len(rhs)-1,-1,-1):
        x[k]=(y[k]-(off[k]*x[k+1] if k+1<len(rhs) else 0))/pivots[k]
    return x

def rod_value(n,site,h):
    radius=min(h-1,n)
    size=min(n,2*radius+1)
    if size==n:
        # Eliminate every site other than the requested one, leaving a scalar Schur complement.
        sites=[(site+j)%n for j in range(n)]
        rhs=[control(i,0) for i in sites]
        q=[F(0)]*(n-1)
        q[0]=-bond(sites[0],n); q[-1]=-bond(sites[-1],n)
        off=[-bond(i,n) for i in sites[1:-1]]
        diag=[F(3,4)]*(n-1)
        b=tridiag(diag,off,rhs[1:]); col=tridiag(diag,off,q)
        dot=lambda left,right:sum(a*b for a,b in zip(left,right))
        value=(rhs[0]-dot(q,b))/(F(3,4)-dot(q,col))
    else:
        sites=[(site+j)%n for j in range(-radius,radius+1)]
        diag=[F(3,4)]*len(sites)
        off=[-bond(i,n) for i in sites[:-1]]
        value=tridiag(diag,off,[control(i,0) for i in sites])[radius]
    return value,size

def rod(n,eps):
    h=horizon(eps); s=n//2
    x,reads=rod_value(n,s,h)
    bound=F(0) if reads==n else 2*HALF**h
    out=dict(n=n,epsilon=str(eps),depth=h,reads=reads,approximation=str(x),tail_bound=str(bound))
    if n<=151:
        exact,_=rod_value(n,s,n)
        err=abs(exact-x)
        assert err<=bound
        out.update(error=float(err),exact_target=str(exact))
    return out


def bounded_compositions(total, d, n):
    # Visit valid antidiagonal coordinates with bounded-delay generation for fixed d.
    if d==1:
        if 0<=total<n:
            yield (total,)
        return
    for first in range(max(0,total-(d-1)*(n-1)),min(n-1,total)+1):
        for tail in bounded_compositions(total-first,d-1,n):
            yield (first,)+tail

def transport(n,d,eps,full=False):
    horizon_full=1+d*(n-1)
    h=horizon_full if full else min(horizon(eps),horizon_full)
    upper={}
    reads=0
    strides=tuple(n**k for k in range(d))
    for radius in range(h-1,-1,-1):
        layer={}
        for ix in bounded_compositions(radius,d,n):
            site=sum((n-1-c)*st for c,st in zip(ix,strides))
            x=control(site,0)
            for k in range(d):
                neighbor=ix[:k]+(ix[k]+1,)+ix[k+1:]
                weight=F(1+((site^k)%2),4*d)
                x+=weight*upper.get(neighbor,0)
            layer[ix]=x
            reads+=1
        upper=layer
    return upper[(0,)*d],reads,h

def transport_result(n,d,eps):
    y,reads,h=transport(n,d,eps)
    bound=F(0) if h>=1+d*(n-1) else 2*HALF**h
    result=dict(side=n,dimension=d,epsilon=str(eps),upstream_depth=h,input_reads=reads,certified_bound=str(bound),answer=str(y))
    if n**d<=10000:
        exact,full,_=transport(n,d,eps,True)
        assert abs(exact-y)<=bound and full==n**d
        result.update(exact_full_reads=full,actual_difference=float(abs(exact-y)))
    return result

if __name__=='__main__':
    results={'nonlinear': [nonlinear(n,T,e) for n,T,e in
                          [(5,9,F(1,16)),(11,10,F(1,64)),(17,12,F(1,32)),(23,15,F(1,64))]],
             'screened_rod': [rod(n,F(1,256)) for n in [7,19,101,1009,1000000007]],
             'upwind_transport':[transport_result(n,d,F(1,128)) for n,d in [(11,2),(21,3),(1000003,3)]]}
    path=Path(__file__).with_name('examples.json')
    path.write_text(json.dumps(results,indent=2)+'\n')
    for r in results['nonlinear']:
        print(r['grid_side'],r['time'],r['full_updates'],r['cone_updates'],r['actual_difference_decimal'],r['certified_bound'])
    for r in results['screened_rod']:
        print(r['n'],r['reads'],r['tail_bound'],r.get('error','local-only'))

    for r in results['upwind_transport']:
        print(r['side'],r['dimension'],r['input_reads'],r['certified_bound'],r.get('actual_difference','local-only'))
