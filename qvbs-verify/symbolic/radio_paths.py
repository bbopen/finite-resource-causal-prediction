"""Direct microstep replay of attained extrema using the source synchronizations."""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import json
D=Path(__file__).resolve().parent
m=json.loads((D.parent/'cache/dtmc/bluetooth/bluetooth.jani').read_text(),parse_float=F)
fun={f['name']:f['body'] for f in m['functions']}
def expr(e):
    if isinstance(e,(bool,int)):return repr(e)
    if isinstance(e,F):
        assert e.denominator==1;return str(int(e))
    if isinstance(e,str):return e
    op=e['op']
    if op=='call':return expr(fun[e['function']])
    if op=='¬':return f"(not {expr(e['exp'])})"
    if op=='ite':return f"({expr(e['then'])} if {expr(e['if'])} else {expr(e['else'])})"
    a,b=expr(e['left']),expr(e['right'])
    if op=='min':return f'min({a},{b})'
    if op=='/':return f'F({a},{b})'
    o={'=':'==','≠':'!=','<':'<','>':'>','≤':'<=','≥':'>=','∧':'and','∨':'or','+':'+','-':'-'}[op]
    return f'({a} {o} {b})'
def bytecode(e):return compile(expr(e),'JANI','eval')
rows=[]
for a in m['automata']:
    local=[]
    for e in a['edges']:
        branches=[(bytecode(d.get('probability',{'exp':1})['exp']),
                   [(u['ref'],bytecode(u['value'])) for u in d['assignments']]) for d in e['destinations']]
        local.append((e.get('action'),bytecode(e.get('guard',{'exp':True})['exp']),branches))
    rows.append(local)
names={'__builtins__':{},'F':F,'min':min}
def reach(start):
    work=[(start,F(1),0)];expect=mass=0
    while work:
        s,p,cost=work.pop()
        if s['rec']==s['mrec']:
            mass+=p;expect+=p*cost;continue
        enabled=[[(a,b) for a,g,b in r if eval(g,names,s)] for r in rows]
        choices=[(b,) for r in enabled for a,b in r if a is None]
        for sync in m['system']['syncs']:
            parts=[[b for a,b in r if a==label] for label,r in zip(sync['synchronise'],enabled) if label is not None]
            choices.extend(product(*parts))
        combined,=choices
        # The last reply is a stopping edge with identical counter and reward on
        # every branch. Sum its branch probabilities without enqueuing 128 copies.
        terminal_sum=0
        for dests in product(*combined):
            u={};prob=p
            for q,updates in dests:
                prob*=eval(q,names,s)
                for ref,val in updates:
                    assert ref not in u;u[ref]=eval(val,names,s)
            stepcost=u.pop('time',0)
            if u.get('rec')==s['mrec']:
                terminal_sum+=prob;expect+=prob*(cost+stepcost)
            else:work.append((s|u,prob,cost+stepcost))
        mass+=terminal_sum
    assert mass==1
    return expect
def attained(case):
    count,send,freq,train,c,rep,z=case
    s=dict(mrec=count,y1=0,receiver=0,freq1=0,train1=0,z1=z,f1=1,t1=0,
           send=send,freq=freq,train=train,c=c,rep=rep,rec=0)
    assert eval(bytecode(m['restrict-initial']['exp']),names,s)
    return reach(s)
cases=[(1,1,1,0,1,1,1),(1,1,2,0,3,128,1),(2,1,1,0,3,1,4095),(2,1,2,1,1,128,4060)]
result=list(map(attained,cases))
def check(w):
    if w!=result:raise ValueError('false path reward')
check([2,8229,146,16565])
try:check([2,8229,146,16566])
except ValueError:print("direct JANI path replay",result,"corruption rejected")
else:raise RuntimeError("false path accepted")
