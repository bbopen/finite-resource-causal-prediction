"""Exact checked checkpoints for analog LTI and separated switched streaming systems."""
from ctypes import CDLL, c_void_p, c_char_p, c_uint, POINTER, byref
from importlib.resources import files
from platform import system
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from math import sqrt, log2
import json
import random
import sympy as sy

HERE = Path(__file__).resolve().parent
SMT = HERE / 'smt'
SMT.mkdir(exist_ok=True)
z = CDLL(str(files("z3") / "lib" / {"Linux": "libz3.so", "Darwin": "libz3.dylib", "Windows": "libz3.dll"}[system()]))
for name, args, out in [
    ('Z3_mk_config', [], c_void_p),
    ('Z3_del_config', [c_void_p], None),
    ('Z3_mk_context', [c_void_p], c_void_p),
    ('Z3_del_context', [c_void_p], None),
    ('Z3_get_version', [POINTER(c_uint)] * 4, None),
    ('Z3_eval_smtlib2_string', [c_void_p, c_char_p], c_char_p),
]:
    fn = getattr(z, name)
    fn.argtypes = args
    fn.restype = out
version = [c_uint() for _ in range(4)]
z.Z3_get_version(*(byref(x) for x in version))
checked = []


def rat(x):
    f = F(x)
    if f < 0:
        return '(- ' + rat(-f) + ')'
    return str(f.numerator) if f.denominator == 1 else f'(/ {f.numerator} {f.denominator})'


def test(name, decls, assumptions, violations, expected='unsat'):
    term = violations[0] if len(violations) == 1 else '(or ' + '\n'.join(violations) + ')'
    script = '(set-option :timeout 20000)\n(define-fun mag ((v Real)) Real (ite (>= v 0) v (- v)))\n'
    script += ''.join(f'(declare-const {v[0]} {v[1]})\n' if isinstance(v, tuple) else f'(declare-const {v} Real)\n' for v in decls)
    script += ''.join(f'(assert {v})\n' for v in assumptions + [term]) + '(check-sat)\n'
    (SMT / f'{name}.smt2').write_text(script)
    config = z.Z3_mk_config()
    context = z.Z3_mk_context(config)
    z.Z3_del_config(config)
    try:
        actual = z.Z3_eval_smtlib2_string(context, script.encode()).decode().strip()
    finally:
        z.Z3_del_context(context)
    if actual != expected:
        raise AssertionError((name, actual, expected))
    checked.append(dict(obligation=name, result=actual, disjuncts=len(violations)))


def tree(limit):
    # Positions are newest first. 0 has binary contraction cost 1, 1 costs 2.
    pending = [((), 0)]
    nodes, leaves = [], []
    while pending:
        word, weight = pending.pop()
        nodes.append(word)
        if weight >= limit:
            leaves.append(word)
        else:
            for symbol in (0, 1):
                pending.append((word + (symbol,), weight + 1 + symbol))
    return nodes, leaves


def shorten(word, limit):
    weight = 0
    for i, sym in enumerate(word, 1):
        weight += sym + 1
        if weight >= limit:
            return word[:i]
    return word


def interval(word, limit):
    saturated = sum(x + 1 for x in word) >= limit
    lo, hi = (F(0), F(1)) if saturated else (F(1, 2), F(1, 2))
    for sym in reversed(word):
        lo, hi = apply(sym, lo), apply(sym, hi)
    return lo, hi


def apply(sym, x):
    return (x + 3)/4 if sym else x/2


def machines(p):
    # At this tolerance cutoff epsilon*2 suffices for midpoint readout.
    eps = F(1, 2**p)
    nodes, _ = tree(p - 1)
    _, lower_leaves = tree(p - 3)
    boxes = {w: interval(w, p - 1) for w in nodes}
    discharge = p in (6, 9, 12)
    bad_step, bad_output = [], []
    for w, (lo, hi) in boxes.items():
        prediction = (lo + hi) / 2
        assert (hi-lo)/2 <= eps
        if discharge:
            bad_output.append(f'(and (<= {rat(lo)} x {rat(hi)}) (> (mag (- x {rat(prediction)})) {rat(eps)}))')
        for sym in (0, 1):
            nxt = shorten((sym,) + w, p - 1)
            left, right = boxes[nxt]
            assert left <= apply(sym, lo) <= apply(sym, hi) <= right
            if discharge:
                y = '(/ (+ x 3) 4)' if sym else '(/ x 2)'
                bad_step.append(f'(and (<= {rat(lo)} x {rat(hi)}) (or (< {y} {rat(left)}) (> {y} {rat(right)})))')
    # All words have a common time. Left-padding chronological histories by zero
    # corresponds to appending zeros at the oldest end in this representation.
    t = max(map(len,lower_leaves))
    values = []
    for word in lower_leaves:
        x = F(1, 2)
        for sym in reversed(word + (0,)*(t-len(word))):
            x = apply(sym, x)
        values.append(x)
    values.sort()
    gaps = [b-a for a,b in zip(values,values[1:])]
    assert min(gaps) > 2*eps
    if discharge:
        test(f'ifs_p{p}_all_transitions', ['x'], [], bad_step)
        test(f'ifs_p{p}_all_outputs', ['x'], [], bad_output)
        # In 1D, incompatibility of adjacent sorted witnesses proves it for all pairs.
        test(f'ifs_p{p}_all_lower_witness_neighbors', ['y'], [], [
            f'(and (<= (mag (- y {rat(a)})) {rat(eps)}) (<= (mag (- y {rat(b)})) {rat(eps)}))'
            for a,b in zip(values,values[1:])])
    return dict(p=p, upper_codes=len(nodes), lower_witnesses=len(lower_leaves),
                upper_bits=(len(nodes)-1).bit_length(), lower_bits=(len(lower_leaves)-1).bit_length(),
                lower_common_time=t, min_witness_separation=str(min(gaps)))


def symbolic():
    test('shared_output_incompatibility', ['x','y','p','e'],
         ['(>= e 0)','(> (mag (- x y)) (* 2 e))'],
         ['(and (<= (mag (- x p)) e) (<= (mag (- y p)) e))'])
    test('ifs_suffix_error', ['x','y','r','D','e'],
         ['(>= D 0)','(<= 0 r 1)','(<= (mag (- x y)) D)','(<= (* r D) e)'],
         ['(> (mag (* r (- x y))) e)'])
    test('ifs_suffix_separation', ['d','g','r','h','e'],
         ['(> g 0)','(>= d g)','(>= h 0)','(> r h)','(= (* g h) (* 2 e))'],
         ['(<= (* r d) (* 2 e))'])
    test('ifs_fibonacci_mass_split', ['a','m'],
         ['(= (+ a (* a a)) 1)','(> a 0)','(>= m 0)'],
         ['(distinct (+ (* m a) (* m a a)) m)'])
    test('ifs_separation_one_step', ['x','y'], ['(<= 0 x 1)','(<= 0 y 1)'],
         ['(< (- (/ (+ y 3) 4) (/ x 2)) (/ 1 4))'])
    test('ifs_overlap_negative_control', ['a','b'], ['(= a (/ 1 2))','(= b 0)'],
         ['(= (/ a 2) (+ (/ b 2) (/ 1 4)))'], 'sat')
    test('lti_quantized_tracking_symbolic_epsilon', ['e0','e1','u','v','eps'],
         ['(> eps 0)','(<= (mag e0) eps)','(<= (mag e1) eps)',
          '(<= (mag u) (/ eps 4))','(<= (mag v) (/ eps 4))'],
         ['(> (mag (+ (/ e0 2) (/ e1 4) u)) eps)',
          '(> (mag (+ (/ e0 4) (/ e1 2) v)) eps)'])
    test('lti_rc_positive_invariance', ['x','y','u'],
         ['(<= (mag x) 1)','(<= (mag y) 1)','(<= (mag u) 1)'],
         ['(> (mag (+ (/ x 2) (/ y 4) (/ u 4))) 1)',
          '(> (mag (+ (/ x 4) (/ y 2))) 1)'])
    test('lti_block_geometric_sum', ['q','g','m','tail'],
         ['(<= 0 q)','(< q 1)','(>= g 0)','(= (* (- 1 q) m) g)','(<= tail m)'],
         ['(> (+ g (* q tail)) m)'])
    test('lti_unobservable_counterexample', ['x','y'], ['(distinct x y)'],
         ['(= (* 0 x) (* 0 y))'], 'sat')



def exact_binary_rc():
    # Symbolic for every k>=1: width=4^-k and the discarded suffix digit b.
    test('base4_all_k_online_invariant', ['x','z','w','b','u','nextlo','nextx'],
         ['(> w 0)','(<= 0 b 1)','(<= z x (+ z w))',
          '(= nextlo (/ (- (+ z (* 3 u)) (* 3 b w)) 4))',
          '(= nextx (/ (+ x (* 3 u)) 4))'],
         ['(< nextx nextlo)','(> nextx (+ nextlo w))'])
    test('base4_integer_injectivity', [(name,'Int') for name in ['a','b','i','j']],
         ['(<= 0 i 1)','(<= 0 j 1)','(= (+ (* 4 a) i) (+ (* 4 b) j))'],
         ['(distinct a b)','(distinct i j)'])
    test('base4_integer_digitial_separation', [('a','Int'),('b','Int'),'r','w','eps'],
         ['(distinct a b)','(> w 0)','(<= 0 eps w)',
          '(<= (mag (- (* 3 a w) r)) eps)','(<= (mag (- (* 3 b w) r)) eps)'],
         ['true'])
    rows = []
    for p in (1,2,3,6,10,16,20):
        k = p//2
        width = F(1,4**k)
        bottom = [sum((3*width*4**j*((code>>j)&1) for j in range(k)), F(0))
                  for code in range(2**k)]
        assert len(set(bottom)) == 2**k and width/2 <= F(1,2**p)
        for code in range(2**k):
            for u in (0,1):
                # The newest digit occupies the highest position, so a new digit
                # shifts the old word right. k=0 is a single constant cell.
                new = (code//2 + u*(2**(k-1))) if k else 0
                lo = bottom[new]
                assert lo <= (bottom[code]+3*u)/4
                assert (bottom[code]+width+3*u)/4 <= lo+width
        values = sorted(bottom)
        if k:
            assert min(b-a for a,b in zip(values,values[1:])) == 3*width > F(2,2**p)
        rows.append(dict(accuracy_bits=p,exact_persistent_bits=k,codes=2**k,
                         certified_error=str(width/2),lower_witness_common_time=k))
    return rows


def binary_rc_all_eps():
    test('binary_rc_all_a_closed_interval', ['delta','width','a','b'],
         ['(<= 0 delta width)','(<= 0 a 1)','(<= 0 b 1)'],
         ['(< (+ (* a delta) (* (- 1 a) b width)) 0)',
          '(> (+ (* a delta) (* (- 1 a) b width)) width)'])
    test('binary_rc_all_parent_gap', ['a','scale','width','x','y'],
         ['(<= 0 a (/ 1 3))','(>= scale 0)','(<= 0 width (* scale a))',
          '(<= 0 x 1)','(<= 0 y 1)'],
         ['(< (* scale (- (+ (* a y) (- 1 a)) (* a x))) width)'])
    test('binary_rc_inside_parent_packing', ['lo','w','tail','eps','out'],
         ['(> w 0)','(<= 0 eps)','(<= 0 tail 1)',
          '(< (* w tail) (- w (* 2 eps)))',
          '(<= (mag (- out lo)) eps)'],
         ['(<= (mag (- out (+ lo (* w (- 1 tail))))) eps)'])
    test('binary_rc_parent_gap_exceeds_class', ['a','x','y'],
         ['(= a (/ 2 5))','(= x 1)','(= y 0)'],
         ['(< (- (+ (* a y) (- 1 a)) (* a x)) a)'], 'sat')
    rows = []
    for a in [F(1,3),F(1,4),F(2,9),F(1,5)]:
        boundary = a**3/2
        for eps in [F(1,2),F(2,3),boundary*F(127,128),boundary,boundary*F(129,128),F(1,100)]:
            k = 0
            while a**k > 2*eps:
                k += 1
            lows = []
            for code in range(2**k):
                lo = sum(((1-a)*a**(k-1-j)*((code>>j)&1) for j in range(k)), F(0))
                lows.append(lo)
            width = a**k
            assert width/2 <= eps
            for code,lo in enumerate(lows):
                for u in [0,1]:
                    nxt=(code//2+u*2**(k-1)) if k else 0
                    # Affine monotonicity reduces interval containment to its endpoints.
                    assert lows[nxt] <= a*lo+(1-a)*u
                    assert a*(lo+width)+(1-a)*u <= lows[nxt]+width
            M = 0
            if k:
                parent = a**(k-1)
                while parent*(1-a**M) <= 2*eps:
                    M+=1
                values=[]
                for digits in product((0,1),repeat=k-1):
                    for state in [F(0),1-a**M]:
                        for u in digits:
                            state = a*state+(1-a)*u
                        values.append(state)
                values.sort()
                assert len(values)==2**k
                assert all(y-x>2*eps for x,y in zip(values,values[1:]))
            rows.append(dict(retention=str(a),epsilon=str(eps),exact_bits=k,exact_labels=2**k,
                             lower_common_time=M+k-1 if k else 0))
    return rows

def analog():
    # Coupled two-temperature physical sample map, with one input and one sensor.
    A = sy.Matrix([[sy.Rational(1,2),sy.Rational(1,4)], [sy.Rational(1,4),sy.Rational(1,2)]])
    B = sy.Matrix([sy.Rational(1,4),0]); C = sy.Matrix([[1,0]])
    # Inputs in chronological order; current and next readout with a zero future.
    R = (A*B).row_join(B)
    O = C.col_join(C*A)
    G = O*R
    assert abs(G.det()) == sy.Rational(1,256)
    # Independent exact simulation of a rational grid encoder without history reads.
    p = 8; eps = F(1, 2**p); spacing = eps/2
    true = [F(0),F(0)]; approx = true.copy()
    rand = random.Random(321); worst=F(0)
    for phase in range(384):
        u = F(rand.randrange(-256,257),256) if phase%7 else F(1)
        def step(z): return [(2*z[0]+z[1]+u)/4,(z[0]+2*z[1])/4]
        true = step(true)
        approx = [spacing*round(v/spacing) for v in step(approx)]
        worst=max(worst,*(abs(a-b) for a,b in zip(true,approx)))
        assert worst <= eps and all(abs(v)<=1 for v in approx)
    return dict(epsilon=str(eps), signed_determinant=str(G.det()), mixed_input_output_map=G.tolist().__str__(),
                reachable_rank=R.rank(), observable_rank=O.rank(), test_ticks=384,
                worst_observed_error=float(worst), bound=float(eps), lower_bits=2*p-8,
                upper_bits=((4*2**p+1)**2-1).bit_length())


if __name__ == '__main__':
    symbolic()
    data = dict(z3_version='.'.join(str(v.value) for v in version),
                analog=analog(), binary_rc_all_eps=binary_rc_all_eps(), exact_binary_rc=exact_binary_rc(), digital=[machines(p) for p in (6,8,9,10,12,16,20)],
                digital_exponent=log2((1+sqrt(5))/2), z3=checked)
    (HERE/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data['analog'])
    print(*(str(x) for x in data['digital']),sep='\n')
    print(data['z3_version'],len(checked),'Z3 obligations')
