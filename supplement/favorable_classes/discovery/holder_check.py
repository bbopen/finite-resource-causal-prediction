"""All continuous admissible inputs on a small spatially correlated load grid."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'local'))
from check import run
L=F(1,4)
weights=list(map(lambda x:F(x,9),(1,2,3,2,1)))
out={}
def num(f):
    f=F(f)
    return f'(/ {f.numerator} {f.denominator})'
def sm(f): return '(+ 0 '+' '.join(f)+')'
def total(terms): return sm([f'(* {num(w)} {x})' for w,x in zip(weights,terms)])
for q in (1,2,3):
    candidates=[]
    for S in combinations(range(len(weights)),q):
        distance=[min(abs(i-j) for j in S) for i in range(len(weights))]
        d=[min(1,L*x) for x in distance]
        loss=sum(w*x for w,x in zip(weights,d))
        candidates.append((loss,S,distance))
        # On the all-zero transcript +/-d are both admissible and indistinguishable.
        assert all(d[j]==0 for j in S) and all(abs(i-j)<=L for i,j in zip(d,d[1:]))
    radius,S,distance=min(candidates)
    names=[f'x{i}' for i in range(len(weights))]
    est=[names[min(S,key=lambda j:abs(i-j))] if L*distance[i]<=1 else '0' for i in range(len(weights))]
    src=['(set-logic QF_LRA)','(define-fun ab ((t Real)) Real (ite (< t 0) (- t) t))']
    src.extend(f'(declare-const {v} Real)' for v in names)
    src.extend(f'(assert (<= (ab {v}) 1))' for v in names)
    src.extend(f'(assert (<= (ab (- {a} {b})) {num(L)}))' for a,b in zip(names,names[1:]))
    src.append(f'(define-fun err () Real (ab (- {total(names)} {total(est)})))')
    for sense,want in [('>','unsat'),('=','sat')]:
        key=f'holder_q{q}_'+('upper' if sense=='>' else 'attained')
        path=HERE/'smt'/(key+'.smt2')
        path.write_text('\n'.join([*src,f'(assert ({sense} err {num(radius)}))','(check-sat)'])+'\n')
        record=run(path)
        assert record['result']==want
        out[key]=dict(status=want,exact_radius=str(radius),optimal_locations=S)
(HERE/'holder_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
