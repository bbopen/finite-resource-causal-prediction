"""Independent certificate verification for a proposed sparse adjoint and load set."""
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from discover import ThermalGrid, noise_discount, D

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    if type(value) is int or (type(value) is str and value.isascii() and value.isdigit()):
        return int(value)
    raise ValueError("Expected an exact integer")


def verify(doc, *, expected=(2**20, 8, F(1, 100), False)):
    task = doc['side'], doc['bits'], F(doc['epsilon']), doc['noisy']
    require(type(task[0]) is int and type(task[1]) is int and type(task[3]) is bool
            and task == expected, "Witness describes a different sensing task")
    side = doc['side']
    grid = ThermalGrid(side)
    eps, K = F(doc['epsilon']), 2**doc['bits']
    den = integer(doc['denominator'])
    require(den > 0 and K >= 2, "Invalid scale or alphabet")
    visit = {(i,j):F(integer(v),den) for i,j,v in doc['visits']}
    require(len(visit)==len(doc['visits']) and all(x>0 for x in visit.values()), "Invalid sparse adjoint")
    residual = defaultdict(F, {(0,0):F(1)})
    absorption = {}
    for site,v in visit.items():
        require(all(type(x) is int and grid.wrap(x)==x for x in site), "Invalid site coordinate")
        killing,row = grid.row(site)
        require(min(killing,*(c for _,c in row))>=0 and killing+sum(c for _,c in row)==D, "Invalid operator row")
        residual[site] -= v
        for j,c in row:
            residual[j] += v*c/D
        absorption[site] = v*killing/D
    # This check, as opposed to a replay of how visit was generated, establishes
    # the retained weights as componentwise lower bounds on exact influence.
    require(min(residual.values())>=0, "Negative residual")
    tail = sum(residual.values())
    require(sum(absorption.values())+tail==1, "Residual mass mismatch")
    sites = list(map(tuple,doc['load_sites']))
    require(len(set(sites))==len(sites) and len(sites)>0, "Invalid read set")
    require(all(len(i) == 2 and all(type(x) is int for x in i) and i in visit for i in sites),
            "Selected load has no certified weight")
    score={i:l*noise_discount(i,doc['noisy']) for i,l in absorption.items()}
    chosen = sum(score.get(i,0) for i in sites)
    best_smaller = sum(sorted(score.values(),reverse=True)[:len(sites)-1])
    U = 1-(1-F(1,K))*chosen
    L = 1-(1-F(1,K))*min(1,best_smaller+tail)
    require(U<=eps<L, "Read budgets do not straddle the tolerance")
    return dict(checked_operator_rows=len(grid.cache),residual_support=sum(x!=0 for x in residual.values()),
                input_reads=len(sites),true_worst_error_at_most=str(U),
                best_worst_error_with_one_fewer_at_least=str(L),tail_mass=str(tail))


if __name__=='__main__':
    witness=json.loads((HERE/'witness.json').read_text())
    result=verify(witness)
    # Negative controls for source certification and for advertised online input budget.
    import copy
    for key in ('visits','load_sites'):
        corrupt=copy.deepcopy(witness)
        if key=='visits':
            corrupt['visits'][0][2]=str(100000*int(corrupt['denominator']))
        else:
            corrupt['load_sites'].pop()
        try:
            verify(corrupt)
        except ValueError:
            result['rejected_corrupt_'+key]=True
        else:
            raise AssertionError('corrupted witness accepted')
    print(json.dumps(result,indent=2))
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
