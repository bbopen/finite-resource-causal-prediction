"""CPU replay from the two compressed bias tables. No CUDA or SciPy required."""
from bias_header import D,F,header,require
import sys,os,subprocess
n=int(sys.argv[1]);assert 140<=n<=400
os.environ['TMPDIR']=str(D)
from layers import specs
def sample_rows(w,out):
    h=[F(x) for x in w['h']]
    def value(state):
        x,y,z=state; scaled=[F(v,50) for v in state]
        return sum(c*scaled[0]**i*scaled[1]**j*scaled[2]**k
                   for c,(layer,(i,j,k)) in zip(h,specs(w['d'],w['k']),strict=True)
                   if layer in (-1,x))
    for line in out.splitlines():
        if not line.startswith('sample '):continue
        _,sx,sy,sz,*numbers=line.split()
        x,y,z=map(int,(sx,sy,sz))
        bound,d,*succ=[F(float.fromhex(num)) for num in numbers]
        rates=[90,F(x,500)+F(170*x*z,100*x+1),F(11*x,10),F(93*y,100),F(96*z,100)]
        targets=[(x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z+1),(x,y,z-1)]
        full=d+value((x,y,z))
        actual=w['sign']*(x==0)+sum(q*(dnext+value(t)-full)
                                      for q,dnext,t in zip(rates,succ,targets) if q)
        require(actual<=bound,'host rounding or reaction mismatch')
bounds={};exterior={}
single=sys.argv[2:] in (['--upper'],['--lower'])
for sign in ([1 if sys.argv[2]=='--upper' else -1] if single else (1,-1)):
    w,hdr=header(sign)
    exe=D/f'read-bias-{sign}'
    subprocess.run(['g++','-O3','-frounding-math','-ffp-contract=off',f'-DHEADER="{hdr.name}"',
                    D/'biascheck.cpp',D/'readbias.cpp','-o',exe],check=True)
    src=D/f'bias-{n}-{sign}.zst'
    with subprocess.Popen(['zstd','-dc',src],stdout=subprocess.PIPE) as p:
        out=subprocess.check_output([exe,str(n)],stdin=p.stdout,text=True)
        require(p.wait()==0,'damaged compressed stream')
    sample_rows(w,out)
    require(out.count('sample ')==7,'missing sample rows')
    print('seven exact rational row comparisons passed')
    print('\n'.join(s for s in out.splitlines() if not s.startswith('sample ')))
    exterior[sign]=F(w['g'])-F(1,4)
    bounds[sign]=max(exterior[sign],F(float.fromhex(out.splitlines()[-1])))
if single:
    print("signed bound",bounds[sign]);sys.exit(0)
l,u=-bounds[-1],bounds[1]
require(0<=l<=u<=1,"invalid interval")
print("exact",l,u,"width",u-l)
margin=sum(bounds.values())-sum(exterior.values())
require(margin>0,"missing exterior drift margin")
tail=(u-l)/margin
print("tail beyond halo",tail,"decimal",float(tail))
if len(sys.argv)>2:
    a,b=map(F,sys.argv[2:]);require(a<=l and u<=b,"claimed rounded interval too narrow")
