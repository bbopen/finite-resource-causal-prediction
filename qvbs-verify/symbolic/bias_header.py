"""Generate a rounded-up polynomial residual and run a finite-correction checker."""
import os,sys,subprocess,json,math
from layers import D,F,slab,plus,restrict,den,replay,require
def up(v):
    f=float(v)
    if F(f)<v:f=math.nextafter(f,math.inf)
    return f.hex()
def header(sg):
    w=json.loads((D/f'layers-4-3-mt-{sg}.json').read_text())
    require((w["d"],w["k"],w["grid"],w["sign"])==(4,3,"mt",sg),"wrong exterior")
    print("exterior coefficients",replay(w),flush=True)
    rows=[]
    for x in [0,1,2,3,4,None]:
        ps,_=slab(4,3,(x,x) if x is not None else (5,10))
        r={}
        for p,h in zip(ps[:-1],w['h'],strict=True):r=plus(r,p,F(h))
        if x==0:r=plus(r,restrict(den,0),sg)
        require(all(max(t)<=5 for t in r),"coefficient table overflow")
        # Convert normalized coordinates to raw copy numbers for exact Horner evaluation.
        rows.append('{'+','.join('{'+','.join('{'+','.join(up(r.get((i,j,k),0)*F(1,50)**(i+j+k)) for k in range(6))+'}' for j in range(6))+'}' for i in range(6))+'}')
    hdr=D/f'residual-{sg}.inc'
    hdr.write_text('const double coeff[6][6][6][6]={'+','.join(rows)+'};\n')
    return w,hdr
