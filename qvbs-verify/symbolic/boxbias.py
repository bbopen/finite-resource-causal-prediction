"""Generate a rounded-up polynomial residual and run a finite-correction checker."""
import os,sys,subprocess,json,math
from layers import D,F,slab,plus,restrict,den,replay,require
from bias_header import header
sign,n,goal,iterations=sys.argv[1:]
sg=int(sign); N=int(n)
require(sg in [-1,1] and 140<=N<=400,"unsupported parameters")
w,hdr=header(sg)
os.environ['TMPDIR']=str(D)
# CUDA performs proposal arithmetic only. A separately compiled host translation unit
# checks all finite rows and the one-cell halo under upward rounding.
obj=D/f'check-{sg}.o'
subprocess.run(['g++','-O3','-std=c++17','-frounding-math','-ffp-contract=off',f'-DHEADER="{hdr.name}"','-c',D/'biascheck.cpp','-o',obj],check=True)
exe=D/f'bias-{sg}'
subprocess.run(['nvcc','-O3','-arch=sm_121','-std=c++17',D/'bias.cu',obj,'-lcublas','-o',exe],check=True)
out=subprocess.check_output([exe,n,goal,iterations],text=True)
print(out,flush=True,end='')
finite=F.from_float(float.fromhex(out.splitlines()[-1]))
ext=F(w['g'])-F(1,4)
print("signed reward upper",max(finite,ext),"decimal",float(max(finite,ext)),flush=True)
