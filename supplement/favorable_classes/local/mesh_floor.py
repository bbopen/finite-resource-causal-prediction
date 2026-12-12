"""Certify exact optimum reads for mesh-refined periodic screened Poisson, κ=1.

FFT supplies candidates. Integer backward residuals give error enclosures and
top-sum tests, independently of FFT or eigensolver precision.
"""
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np

def row(d,n):
    shape=(n,)*d
    scales=np.full(shape,1.)
    lam=4*n*n*np.sin(np.pi*np.arange(n)/n)**2
    for axis in range(d):
        dims=[1]*d; dims[axis]=n; scales+=lam.reshape(dims)
    wt=np.fft.ifftn(1/scales).real
    Q=1<<52
    # Convert to Python integers for residual computations, avoiding overflow.
    q=np.rint(Q*wt).astype(np.int64).astype(object)
    lap=0
    for k in range(d):
        lap+=2*q-np.roll(q,1,axis=k)-np.roll(q,-1,axis=k)
    residual=-(q+n*n*lap); residual.flat[0]+=Q
    rad=max(abs(int(x)) for x in residual.flat)
    required=3*Q//4
    total=0
    for k,x in enumerate(sorted((int(v) for v in q.flat),reverse=True),1):
        prev=total;total+=x
        if total-k*rad>=required:
            assert prev+(k-1)*rad<required
            constant=F(1,2)*F(15,17)**d
            assert F(k,n**d)>=constant
            return dict(d=d,n=n,epsilon='1/4',kappa='1',input_cells=n**d,
                        exact_minimum_reads=k,fraction=k/n**d,
                        certified_theorem_fraction=str(constant),
                        numerator_q52_residual_sup=rad,
                        successful_prefix_lower=str(F(total-k*rad,Q)),
                        preceding_prefix_upper=str(F(prev+(k-1)*rad,Q)))
    raise ArithmeticError("unresolved prefix")

if __name__=='__main__':
    result=[row(d,n) for d,size in ((1,[8,16,32,64,128,256]),(2,[8,16,32,64,128]),(3,[8,16,32])) for n in size]
    Path(__file__).with_name("mesh_floor.json").write_text(json.dumps(result,indent=2)+'\n')
    print([(r['d'],r['n'],r['exact_minimum_reads'],round(r['fraction'],5)) for r in result])
