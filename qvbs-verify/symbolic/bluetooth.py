"""Compile the sender and test predicates from the pinned JANI syntax tree."""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
from fractions import Fraction as F
from pathlib import Path
import hashlib, json, os, subprocess, sys
D=Path(__file__).resolve().parent
model=(D.parent/'cache/dtmc/bluetooth/bluetooth.jani').read_bytes()
if hashlib.sha256(model).hexdigest()!='502e57aa2f1231b5a385509fb9e3abc63ca7337a3c73fb99046f48d8e7d1d3c4':
    raise ValueError("receiver event reduction requires the audited JANI revision")
m=json.loads(model)
from radio_semantics import sync_check
sync_check(m)
ops={'∧':'&&','∨':'||','=':'==','≠':'!=','≤':'<=','≥':'>=','+':'+','-':'-','>':'>','<':'<'}
funcs={f['name']:f['body'] for f in m['functions']}
def expr(t):
    if isinstance(t,(int,str)):return str(t)
    op=t['op']
    if op=='call':return expr(funcs[t['function']])
    if op=='¬':return f"(!{expr(t['exp'])})"
    if op=='ite':return f"({expr(t['if'])}?{expr(t['then'])}:{expr(t['else'])})"
    return f"({expr(t['left'])}{ops[op]}{expr(t['right'])})"

vs='send freq train c rep'.split()
decl='auto [send,freq,train,c,rep]=s;'
code='struct Sender { int send,freq,train,c,rep; };\n'
code+='Sender advance(Sender s,int y1){'+decl+'int receiver=0,matches=0; Sender out=s;'
for e in m['automata'][2]['edges']:
    code+='if('+expr(e['guard']['exp'])+'){++matches;'
    for u in e['destinations'][0]['assignments']:
        code+='out.'+u['ref']+'='+expr(u['value'])+';'
    code+='}'
code+='assert(matches==1);return out;}\n'
for fun in ('success','hear'):
    code+='bool '+fun+'(Sender s,int channel){'+decl+'int f1=channel%16+1,t1=channel/16,train1=t1,freq1=f1;return '+expr(funcs[fun])+';}\n'
weights=[]
for j,d in enumerate(m['automata'][0]['edges'][5]['destinations']):
    p=d['probability']['exp']
    assert p['op']=='/' and d['assignments'][0]['value']==2*j
    weights.append(F(p['left'],p['right']))
assert weights==[F(1,128)]*128
(D/'sender.inc').write_text(code)
os.environ['TMPDIR']=str(D)
subprocess.run(['g++','-O3','-std=c++17',str(D/'clock.cpp'),'-o',str(D/'clock-scan')],check=True)
values=list(map(int,subprocess.check_output([D/'clock-scan'],text=True).split()))
result=[F(v,d) for v,d in zip(values,[1,1,128,128],strict=True)]
def check(w):
    if w!=result:raise ValueError("wrong exact extrema")
print("min,max for one and two replies",*result,flush=True)
check([F(x) for x in sys.argv[1:]] if sys.argv[1:] else result)
try:check(result[:-1]+[result[-1]-F(1,128)])
except ValueError:print("one-numerator corruption rejected")
else:raise RuntimeError("bad witness accepted")
