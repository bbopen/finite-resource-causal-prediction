"""Exact costed-measurement optimization, examples and whole-policy witness generation."""
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SMT = HERE / 'smt'


@dataclass(frozen=True)
class Sensor:
    site: int
    price: int
    noise: F


def plan(gains, radii, sensors, budget):
    """Multiple-choice knapsack, one effective sensor level per coordinate."""
    sites = [[] for _ in gains]
    for index, sensor in enumerate(sensors):
        assert sensor.price > 0 and sensor.noise >= 0
        reduction = abs(gains[sensor.site]) * max(0, radii[sensor.site] - sensor.noise)
        sites[sensor.site].append((sensor.price, reduction, index))
    previous = [(F(0), ()) for _ in range(budget+1)]
    for group in sites:
        current = previous.copy()
        for capacity in range(budget+1):
            for price, reduction, index in group:
                if price <= capacity:
                    value, labels = previous[capacity-price]
                    if value + reduction > current[capacity][0]:
                        current[capacity] = (value+reduction, labels+(index,))
        previous = current
    return previous[-1]


def number(value):
    value = F(value)
    if value < 0:
        return f'(- {number(-value)})'
    if value.denominator == 1:
        return str(value.numerator)
    return f'(/ {value.numerator} {value.denominator})'


def clipped_read_script():
    # Exact sample interval in original units, clipped read center. Handles noise > radius.
    s='''(set-logic QF_LRA)
(declare-const x Real)
(declare-const read Real)
(declare-const radius Real)
(declare-const noise Real)
(define-fun uncertainty () Real (ite (< noise radius) noise radius))
(define-fun available () Real (- radius uncertainty))
(define-fun center () Real
  (ite (< read (- available)) (- available) (ite (> read available) available read)))
(define-fun mag ((a Real)) Real (ite (< a 0) (- a) a))
(assert (and (>= radius 0) (>= noise 0) (<= (mag x) radius)
             (<= (mag (- x read)) noise)))
(assert (or (> (mag (- x center)) uncertainty) (> (mag center) available)))
(check-sat)
'''
    (SMT/'clip_measurement.smt2').write_text(s)


def symbolic(name,variables,hypotheses,negation,logic='QF_NRA'):
    body = [f'(set-logic {logic})','(set-option :timeout 30000)',
            '(define-fun mag ((a Real)) Real (ite (< a 0) (- a) a))']
    body.extend(f'(declare-const {v} Real)' for v in variables.split())
    body.extend(f'(assert {x})' for x in [*hypotheses,negation])
    body.extend(['(check-sat)',''])
    (SMT/(name+'.smt2')).write_text('\n'.join(body))


def make_obligations():
    SMT.mkdir(exist_ok=True)
    clipped_read_script()
    # Nestedness of all replies to sequential requests of different precisions.
    symbolic('nested_observation_fibers', 't r low high x',
             ['(<= (- 1) t 1)', '(<= 0 low high r)',
              '(<= (mag (- x (* t (- r low)))) low)'],
             '(or (> (mag (- x (* t (- r high)))) high) (> (mag x) r))')
    symbolic('transcript_contains_universal_interval','t v best w shift y',
             ['(<= (- 1) t 1)', '(<= 0 v best w)', '(>= shift 0)',
              '(<= (mag (- y (* t best))) (+ (- w best) shift))'],
             '(> (mag (- y (* t v))) (+ (- w v) shift))')
    symbolic('separated_decoder_centers','target gap d err a b',
             ['(> gap 0)','(>= d 0)','(>= err 0)','(< err (+ d (/ gap 2)))',
              '(<= (mag (- a (- target d))) err)', '(<= (mag (- a (+ target d))) err)',
              '(<= (mag (- b (+ target gap d))) err)',
              '(<= (mag (- b (- (+ target gap) d))) err)'],
             '(<= b a)', 'QF_LRA')
    symbolic('attaining_quantization','err rad d center ideal prediction',
             ['(>= rad 0)','(>= d 0)','(>= err 0)','(<= (mag (- ideal center)) (+ rad d))',
              '(<= (mag (- prediction center)) err)'],
             '(> (mag (- ideal prediction)) (+ err rad d))','QF_LRA')
    # If a coarse and fine measurement are both taken, either interval has the same common family.
    symbolic('opposite_noise_worlds','t r low high',
             ['(<= (- 1) t 1)','(<= 0 low high r)'],
             '(or (> (mag (- (+ (* t (- r low)) low) (* t (- r high)))) high) '
             '(> (mag (- (- (* t (- r low)) low) (* t (- r high)))) high))')
    symbolic('data_floor_strict','d w v k eps',
             ['(>= d 0)','(<= 0 v w)','(>= k 1)','(< eps (+ d (- w v) (/ v k)))'],
             '(>= (* k (- eps d (- w v))) v)')
    # Exact recovery on a binary support; a continuous-prior lower bound would be false.
    symbolic('binary_prior_exact','x',
             ['(or (= x (- 1)) (= x 1))'],
             '(distinct x (ite (>= x 0) 1 (- 1)))','QF_LRA')
    # Single exact read, y=x+x, quantized into four bins on [-2,2].
    symbolic('correlated_prior_four_labels','x p',
             ['(<= (- 1) x 1)',
              '(= p (ite (< x (- (/ 1 2))) (- (/ 3 2)) '
              '(ite (< x 0) (- (/ 1 2)) (ite (< x (/ 1 2)) (/ 1 2) (/ 3 2)))))'],
             '(> (mag (- (* 2 x) p)) (/ 1 2))','QF_LRA')
    # Test all ordered distinct pairs in the 3 by 5 product witness grid
    # by allowing Z3 to pick the coordinates and a single shared decoded value.
    pts0=['(- 3)','0','3']; pts1=['(- 5)','(- (/ 5 2))','0','(/ 5 2)','5']
    def member(x,seq):
        return '(or '+' '.join(f'(= {x} {v})' for v in seq)+')'
    constraints=[member(x,pts0) for x in ('x','xx')]+[member(y,pts1) for y in ('y','yy')]
    constraints+=['(or (distinct x xx) (distinct y yy))']
    for c,cent in [('x','cx'),('xx','cx'),('y','cy'),('yy','cy')]:
        constraints+=[f'(<= (mag (- {cent} (+ {c} 1))) 2)',f'(<= (mag (- {cent} (- {c} 1))) 2)']
    symbolic('vector_15_witness_grid','x xx y yy cx cy',constraints,'true','QF_LRA')

def full_policy(tag, gains, radii, sensors, budget, K, delta):
    """Unknown decision tree and arbitrary real decoder at all K+1 hard inputs.

    A single SMT symbol controls each exact observation history, including action order.
    Stopping early and every legal repeated measurement are permitted. Each terminal
    feasibility condition is the actual box of completions of that transcript.
    """
    V, selected = plan(gains,radii,sensors,budget)
    W = sum(abs(g)*r for g,r in zip(gains,radii))
    E = delta + W - V + V/K
    names, lines = {}, ['(set-logic QF_LIRA)','(set-option :timeout 30000)',
                        '(declare-const e Real)','(assert (>= e 0))']
    for k in range(K):
        lines.append(f'(declare-const a{k} Real)')
    for k in range(K-1):
        lines.append(f'(assert (<= a{k} a{k+1}))')
    # Center sorting is w.l.o.g. because labels can be permuted.
    witnesses = [F(2*j,K)-1 for j in range(K+1)]
    def walk(t, transcript, left, seen):
        idx = names.get(transcript)
        if idx is None:
            idx = len(names); names[transcript] = idx
            lines.append(f'(declare-const policy{idx} Int)')
            lines.append(f'(declare-const label{idx} Int)')
            lines.append(f'(assert (and (<= 0 label{idx}) (< label{idx} {K})))')
        possible = [j for j,a in enumerate(sensors) if a.price<=left]
        legal = ' '.join(f'(= policy{idx} {j})' for j in possible)
        admissible = f'(or (= policy{idx} (- 1)) {legal})' if legal else f'(= policy{idx} (- 1))'
        lines.append('(assert '+admissible+')')
        recovered = sum(abs(g)*(r-z) for g,r,z in zip(gains,radii,seen))
        lo=t*recovered-(W-recovered+delta)
        hi=t*recovered+(W-recovered+delta)
        choices = ' '.join(f'(and (= label{idx} {k}) (>= a{k} (- {number(hi)} e)) '
                           f'(<= a{k} (+ {number(lo)} e)))' for k in range(K))
        clauses = [f'(=> (= policy{idx} (- 1)) (or {choices}))']
        for j in possible:
            a = sensors[j]
            unc = min(a.noise,radii[a.site])
            sign = 1 if gains[a.site]>=0 else -1
            reply = t*sign*(radii[a.site]-unc)
            target_seen=seen.copy()
            target_seen[a.site]=min(target_seen[a.site],unc)
            child=walk(t,transcript+((j,reply),),left-a.price,target_seen)
            clauses.append(f'(=> (= policy{idx} {j}) {child})')
        return '(and '+' '.join(clauses)+')'
    paths=[walk(t,(),budget,radii.copy()) for t in witnesses]
    for path in paths: lines.append('(assert '+path+')')
    for at_limit in (True,False):
        relation = '=' if at_limit else '<'
        suff = '_boundary_control' if at_limit else '_strict_lower'
        (SMT/(tag+suff+'.smt2')).write_text('\n'.join(lines+[f'(assert ({relation} e {number(E)}))','(check-sat)','']))
    return dict(gains=list(map(str,gains)), radii=list(map(str,radii)), sensors=[dict(site=a.site,price=a.price,noise=str(a.noise)) for a in sensors],
                budget=budget, labels=K, discrepancy=str(delta),best_recovered=str(V),selected_sensor_indices=selected,
                minimax_error=str(E),distinct_transcripts=len(names),hard_inputs=len(witnesses))


def thermal_example():
    a,eta,delta,target = F(3,4),F(1,100),F(1,200),F(1,50)
    rows=[]
    for bits in (6,7,8,9,10,12,16):
        K=2**bits
        floor=delta+eta+(1-eta)/K
        if target<=floor:
            rows.append(dict(bits=bits,minimum_reads=None,floor=str(floor)))
            continue
        q=0
        def error(q):
            return floor+(1-eta)*(1-F(1,K))*a**q
        while error(q)>target: q+=1
        assert error(q)<=target<error(q-1)
        rows.append(dict(bits=bits,minimum_reads=q,floor=str(floor),
                         achieved=float(error(q)), previous=float(error(q-1))))
    return rows


def main():
    make_obligations()
    case1=full_policy('multifidelity', list(map(F,[3,-2,1])),list(map(F,[1,1,1])),
                      [Sensor(0,1,F(1,2)),Sensor(0,3,F(0)),Sensor(1,1,F(1,4)),Sensor(2,1,F(0))],3,3,F(1,8))
    case2=full_policy('unitcost',list(map(F,[2,-1,1])),list(map(F,[1,2,1])),
                      [Sensor(0,1,F(3,4)),Sensor(1,1,F(1,4)),Sensor(2,1,F(1,2))],2,4,F(0))
    results=dict(policy_cases=[case1,case2],thermal=thermal_example())
    (HERE/'examples.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
