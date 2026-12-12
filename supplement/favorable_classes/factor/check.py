"""Exact scalar row bounds for a diagonal-split four-bit inverse factor."""
from pathlib import Path
from ctypes import CDLL,c_void_p,c_char_p
from importlib.resources import files
from platform import system
from fractions import Fraction as F
import json
from itertools import product
HERE=Path(__file__).resolve().parent
DIR=HERE/'smt'
DIR.mkdir(exist_ok=True)
z=CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
for name,args,out in [('Z3_mk_config',[],c_void_p),('Z3_mk_context',[c_void_p],c_void_p),
                      ('Z3_eval_smtlib2_string',[c_void_p,c_char_p],c_char_p),
                      ('Z3_del_config',[c_void_p],None),('Z3_del_context',[c_void_p],None)]:
    fun=getattr(z,name);fun.argtypes=args;fun.restype=out
results={}
def query(name,variables,assumptions,bad,expected='unsat'):
    src='(set-logic QF_NRA)\n(define-fun ab ((x Real)) Real (ite (< x 0) (- x) x))\n'
    src+=''.join(f'(declare-const {v} Real)\n' for v in variables.split())
    src+=''.join('(assert '+s+')\n' for s in [*assumptions,bad])+'(check-sat)\n'
    (DIR/(name+'.smt2')).write_text(src)
    cfg=z.Z3_mk_config();ctx=z.Z3_mk_context(cfg);z.Z3_del_config(cfg)
    try: ans=z.Z3_eval_smtlib2_string(ctx,src.encode()).decode().strip()
    finally: z.Z3_del_context(ctx)
    assert ans==expected,(name,ans)
    results[name]=ans

g='(/ 5 16)';eta='(/ 1 32)'
valid=['(<= (/ 3 16) b (/ 5 16))',f'(<= (/ 3 16) g {g})',f'(<= (ab (- b g)) {eta})']
query('diagonal','b g',valid,'(> (ab (- (* g g) (* 2 g b))) (/ 25 256))')
query('first_offdiagonal','b g bp gp',valid+[f'(<= 0 bp {g})',f'(<= 0 gp {g})'],
      '(> (ab (- g b (* g gp bp))) (+ (/ 1 32) (/ 125 4096)))')
query('second_offdiagonal','b g',[f'(<= 0 b {g})',f'(<= 0 g {g})'],'(> (ab (* b g)) (/ 25 256))')
query('row_sum','a b c d e',['(<= (ab a) (/ 25 256))',
      '(<= (ab b) (+ (/ 1 32) (/ 125 4096)))','(<= (ab c) (+ (/ 1 32) (/ 125 4096)))',
      '(<= (ab d) (/ 25 256))','(<= (ab e) (/ 25 256))'],
      '(> (+ (ab a) (ab b) (ab c) (ab d) (ab e)) (/ 853 2048))')
query('uncontrolled_factor_can_fail','b g',['(= b (/ 1 4))','(= g 2)'],
      '(> (ab (- (* g g) (* 2 g b))) 1)','sat')

# Independent construction from matrix products on many small open chains.
import sympy as sy
mx=0
for pattern in product((sy.Rational(3,16),sy.Rational(7,32),sy.Rational(9,32),sy.Rational(5,16)),repeat=4):
    A=sy.eye(5);G=sy.eye(5)
    for i,b in enumerate(pattern,1):
        A[i-1,i]=A[i,i-1]=-b
        G[i,i-1]=sy.floor(16*b+sy.Rational(1,2))/16
    R=sy.eye(5)-G*A*G.T
    mx=max(mx,max(sum(abs(v) for v in row) for row in R.tolist()))
assert mx<=sy.Rational(853,2048)
result=dict(z3=results,finite_chains_checked=256,max_observed_norm=str(mx),uniform_bound='853/2048',
            uniform_condition_bound='2901/1195')
(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
