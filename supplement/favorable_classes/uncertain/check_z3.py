"""Check uncertain-RC SMT-LIB/Fixpoint obligations with native Z3's C API."""
from ctypes import CDLL, c_char_p as String, c_uint as UInt, c_void_p as Ptr, POINTER, byref
from importlib.resources import files
from platform import system
from pathlib import Path
import json
Z = CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
def declare(name, args, out):
    fn=getattr(Z,name)
    fn.argtypes=args
    fn.restype=out
    return fn

newcfg=declare('Z3_mk_config',[],Ptr)
newctx=declare('Z3_mk_context',[Ptr],Ptr)
delcfg=declare('Z3_del_config',[Ptr],None)
delctx=declare('Z3_del_context',[Ptr],None)
evalstr=declare('Z3_eval_smtlib2_string',[Ptr,String],String)
newfp=declare('Z3_mk_fixedpoint',[Ptr],Ptr)
incfp=declare('Z3_fixedpoint_inc_ref',[Ptr,Ptr],None)
decfp=declare('Z3_fixedpoint_dec_ref',[Ptr,Ptr],None)
fpfile=declare('Z3_fixedpoint_from_string',[Ptr,Ptr,String],Ptr)
vecsize=declare('Z3_ast_vector_size',[Ptr,Ptr],UInt)
vecget=declare('Z3_ast_vector_get',[Ptr,Ptr,UInt],Ptr)
query=declare('Z3_fixedpoint_query',[Ptr,Ptr,Ptr],int)
answer=declare('Z3_fixedpoint_get_answer',[Ptr,Ptr],Ptr)
strast=declare('Z3_ast_to_string',[Ptr,Ptr],String)
getver=declare('Z3_get_version',[POINTER(UInt)]*4,None)

def run(path):
    cfg=newcfg(); ctx=newctx(cfg); delcfg(cfg)
    try:
        script=path.read_bytes()
        if path.name.startswith("horn_"):
            fp=newfp(ctx); incfp(ctx,fp)
            try:
                queries=fpfile(ctx,fp,script)
                assert vecsize(ctx,queries)==1
                result={-1:"unsat",0:"unknown",1:"sat"}[query(ctx,fp,vecget(ctx,queries,0))]
                invariant=strast(ctx,answer(ctx,fp)).decode()
                return dict(result=result,answer=invariant)
            finally: decfp(ctx,fp)
        return dict(result=evalstr(ctx,script).decode().strip())
    finally: delctx(ctx)

def main():
    root=Path(__file__).resolve().parent
    version=[UInt() for _ in range(4)]
    getver(*(byref(x) for x in version))
    results={'z3_version':'.'.join(str(x.value) for x in version),'queries':{}}
    for path in sorted((root/"smt").glob("*.smt2")):
        record=run(path)
        want='sat' if '_counterexample' in path.name else 'unsat'
        if record['result']!=want: raise ValueError((path,record))
        results['queries'][path.stem]=record
        print(path.stem,record['result'],flush=True)
    (root/'z3_results.json').write_text(json.dumps(results,indent=2)+'\n')

def generate_algebraic_queries():
    from pathlib import Path
    from fractions import Fraction as F
    root=Path(__file__).resolve().parent/'smt'
    root.mkdir(exist_ok=True)
    def emit(name, vars, formulas, bad):
     s="(set-logic QF_NRA)\n"
     for v in vars.split(): s+=f'(declare-const {v} Real)\n'
     s+=''.join('(assert '+a+')\n' for a in formulas+[bad])
     (root/(name+'.smt2')).write_text(s+'(check-sat)\n')
    def lit(x):
     x=F(x)
     return '(/ %d %d)'%(x.numerator,x.denominator) if x.denominator>1 else str(x.numerator)
    params=['(< 0 l h)','(<= h (/ 1 2))']
    emit('older_weights_order_base','l h',params,
     '(<= (* (- 1 h) h) (* (- 1 l) l))')
    emit('older_weights_order_induction','l h G H',params+['(<= 0 G)','(< G H)'],
     '(<= (* h H) (* l G))')
    emit('parameter_pair_nonstrict_induction','a b G H',['(<= 0 a b)','(<= 0 G H)'],
     '(< (* b H) (* a G))')
    emit('d_telescoping','l h p q',params,
     '(distinct (- (* (- 1 h) q) (* (- 1 l) p)) (- (- q p) (- (* h q) (* l p))))')
    emit('suffix_width_symbolic_step','l h p q D W S Wnext bit',params+[
     '(>= p 0)','(>= q 0)','(or (= bit 0) (= bit 1))',
     '(= W (- (+ (- h l) p) D))',
     '(= S (+ D (* (- 1 bit) (- (* (- 1 h) q) (* (- 1 l) p)))))',
     '(= Wnext (- W (* (- 1 bit) (- 1 h) q) (* bit (- 1 l) p)))'],
     '(distinct Wnext (- (+ (- h l) (* l p)) S))')
    emit('prior_match_threshold_equivalence','l h p q d',params+['(>= p 0)','(>= q 0)','(= d (- (* (- 1 h) q) (* (- 1 l) p)))'],
     '(distinct (>= d (* l p)) (>= (* (- 1 h) q) p))')
    emit('threshold_persists_all_later','l h p q',params+['(>= p 0)','(>= q 0)','(>= (* (- 1 h) q) p)'],
     '(< (* (- 1 h) h q) (* l p))')
    emit('matched_suffix_is_good','l h tail d D lo hi',params+['(>= d tail)','(>= D d)','(<= lo hi)','(= (- hi lo) (- (+ (- h l) tail) D))'],
     '(> (- hi lo) (- h l))')
    emit('capped_suffix_is_good','l h tail D lo hi delta',params+['(>= delta 0)','(>= D 0)','(<= lo hi)','(<= tail (* 2 delta))','(= (- hi lo) (- (+ (- h l) tail) D))'],
     '(> (- hi lo) (+ (- h l) (* 2 delta)))')
    emit('binary_output_complement','a x u',['(<= 0 x 1)','(<= 0 a 1)','(or (= u 0) (= u 1))'],
     '(distinct (- 1 (+ (* a x) (* (- 1 a) u))) (+ (* a (- 1 x)) (* (- 1 a) (- 1 u))))')
    emit('midpoint_every_admissible_output','lo hi y e',['(<= lo y hi)','(>= e 0)','(<= (- hi lo) (* 2 e))'],
     '(or (> (- y (/ (+ hi lo) 2)) e) (> (- (/ (+ hi lo) 2) y) e))')
    emit('fixed_ceiling_after_ones_switch','a p x',['(<= 0 a 1)','(<= 0 p 1)','(= x (- 1 p))'],
     '(distinct (* a x) (- a (* a p)))')
    emit('pumping_finite_conflict','l h P Q delta y',params+['(>= delta 0)','(> P (* 2 delta))','(<= 0 Q)','(< Q (- P (* 2 delta)))',
     '(<= (- y (- l P)) (+ (/ (- h l) 2) delta))',
     '(<= (- (- h Q) y) (+ (/ (- h l) 2) delta))'],
     'true')
    emit('large_pole_breaks_monotone_counterexample','l h',['(= l (/ 3 5))','(= h (/ 4 5))'],
     '(< (* (- 1 h) h) (* (- 1 l) l))')
    emit('hidden_pole_floor','l h y e',params+['(>= e 0)','(< (* 2 e) (- h l))',
     '(<= (- y (- 1 h)) e)','(<= (- (- 1 l) y) e)'],'true')
    
    # A whole five-symbol suffix, true pole and starting output universally
    # quantified by negating the safety assertion. Endpoints use l,h, and the true
    # pole never changes within a run. Both values of the newest bit are covered.
    l,h=F(1,4),F(1,2); k=5
    src='(set-logic QF_NRA)\n(set-option :timeout 30000)\n'
    src+='(declare-const a Real)\n(declare-const x Real)\n'
    src+='(assert (<= (/ 1 4) a (/ 1 2)))\n(assert (<= 0 x 1))\n'
    src+=''.join(f'(declare-const b{j} Bool)\n' for j in range(k))
    # Compute current value exactly by chronological recurrence.
    expr='x'
    for j in range(k-1,-1,-1):
     expr=f'(+ (* a {expr}) (ite b{j} (- 1 a) 0))'
    src+=f'(define-fun V () Real {expr})\n'
    # If current is 1, complement the ENTIRE physical trace so latest is 0.
    # The normalized complementary starting state is still in [0,1].
    src+='(define-fun z () Real (ite b0 (- 1 V) V))\n'
    def fsum(terms): return '(+ '+' '.join(terms)+')'
    encl=lambda s: [f'(ite (distinct b{j} b0) {lit((1-s)*s**j)} 0)' for j in range(1,k)]
    src+='(define-fun lo () Real '+fsum(encl(l))+')\n'
    src+='(define-fun hi () Real '+fsum([lit(h**k)]+encl(h))+')\n'
    src+='(assert (or (< z lo) (> z hi)))\n(check-sat)\n'
    (root/'five_symbols_all_poles_all_starts.smt2').write_text(src)
    # Exhaust one complete 14-state Mealy/Moore updater, with the pole symbolic.
    # Every state has a closed interval of polynomials in fixed a as inductive invariant.
    M=4; tol=F(1,8)+F(1,2048)
    states=[(v,'single',m) for v in (0,1) for m in range(1,M+1)]
    states += [(v,'run',r) for v in (0,1) for r in range(2,M+1)]
    def suffix(st):
     v,mode,k=st
     if mode=='single': return [v]+[1-v]*k+([v] if k<M else [])
     return [v]*k+([1-v] if k<M else [])
    def transition(st,u):
     v,mode,k=st
     r=1 if mode=='single' else k
     return (v,'run',min(r+1,M)) if u==v else (u,'single',r)
    def polyform(w,start):
     x=start
     for u in reversed(w):
      x=f'(+ (* a {x}) (- 1 a))' if u else f'(* a {x})'
     return x
    def bounds(w):
     v=w[0]
     lo=sum((1-l)*l**i for i,b in enumerate(w) if b!=v)
     hi=h**len(w)+sum((1-h)*h**i for i,b in enumerate(w) if b!=v)
     return (lo,hi) if not v else (1-hi,1-lo)
    definitions=[]; accuracy=[]; transitions=[]
    for i,st in enumerate(states):
     w=suffix(st)
     for z in (0,1):
      definitions.append(f'(define-fun s{i}_{z} () Real {polyform(w,str(z))})')
     low,high=bounds(w)
     assert high-low<=2*tol
     center=(low+high)/2
     accuracy.extend((f'(< s{i}_0 {lit(center-tol)})',f'(> s{i}_1 {lit(center+tol)})'))
     for u in (0,1):
      st2=transition(st,u); j=states.index(st2)
      assert ([u]+w)[:len(suffix(st2))]==suffix(st2)
      transitions.extend((f'(< {polyform([u],f"s{i}_0")} s{j}_0)',f'(> {polyform([u],f"s{i}_1")} s{j}_1)'))
    head='; States 0..3 = (last 0, singleton after old 1 run length 1..4),\n; 4..7 symmetric singleton; 8..10 = (last 0 run length 2..4), 11..13 symmetric run.\n; Run length 4 in a state means 4 or more. Old input may be lost after checkpoint.\n(set-logic QF_NRA)\n(set-option :timeout 30000)\n(declare-const a Real)\n(assert (<= (/ 1 4) a (/ 1 2)))\n'+'\n'.join(definitions)+'\n'
    for name,cases in [('machine14_all_outputs',accuracy),('machine14_all_transitions',transitions),('machine14_initial',[f'(> s{states.index((0,"run",M))}_0 0)',f'(< s{states.index((0,"run",M))}_1 0)'])]:
     (root/(name+'.smt2')).write_text(head+'(assert (or\n '+'\n '.join(cases)+'))\n(check-sat)\n')
    emit('machine14_at_floor_counterexample','low high floor',[
     f'(= low {lit(l-l**5)})',f'(= high {lit(h-h**11)})',f'(= floor {lit((h-l)/2)})'],
     '(> (- high low) (* 2 floor))')

if __name__=='__main__':
    import sys
    if '--regenerate' in sys.argv:
        generate_algebraic_queries()
    main()
