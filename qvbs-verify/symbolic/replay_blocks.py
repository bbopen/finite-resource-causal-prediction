"""Build the JANI row evaluator, then check the stored supersolution independently of search."""
from block_rows import D,F,require,subprocess,os,code
(D/"block_rows.inc").write_text(code)
os.environ['TMPDIR']=str(D)
exe=D/'read-blocks'
subprocess.run(['g++','-std=c++20','-O3',D/'readblocks.cpp','-o',exe],check=True)
with subprocess.Popen(['zstd','-dc',D/'exploding.upper.zst'],stdout=subprocess.PIPE) as p:
    out=subprocess.check_output([exe],stdin=p.stdout,text=True)
    require(p.wait()==0,'invalid compression')
print(out,end='')
from exact_policy import v
upper=F(int(out.splitlines()[-1]),10**12)
require(v==upper,'positive optimality gap')
print("exact Pmax",v)
