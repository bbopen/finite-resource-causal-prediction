"""Independent finite CTMC replay on Storm's exact JANI builder (StormPy 2, SciPy)."""
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np
import scipy.sparse as sparse
import stormpy

from bulk_solve import CACHE_DIR, select_bias_scale_cases, values_to_dict


def oracle(spec):
    start = monotonic()
    path = CACHE_DIR / "ctmc" / spec["fam"] / spec["jani_file"]
    original = path.read_bytes()
    source = json.loads(original)
    assert json.loads(original,parse_float=Decimal) == json.loads(json.dumps(source),parse_float=Decimal)
    params = values_to_dict(spec["open_vals"])
    for c in source["constants"]:
        if c["name"] in params:
            c["value"] = params[c["name"]]
    jani, props = stormpy.parse_jani_model_from_string(json.dumps(source))
    prop, = [p for p in props if p.get_name()==spec["prop"]]
    m = stormpy.build_model[stormpy.Rational](jani, [prop])
    # For a CTMC, Storm stores raw transition rates and the per-jump
    # conditional expected impulse in its state-action rewards.
    n = m.nr_states
    rates = m.transition_matrix
    exit_rates = m.exit_rates
    if m.reward_models:
        name, = m.reward_models
        r = m.reward_models[name]
        assert not r.has_transition_rewards and name==spec["prop"]
        sr = r.state_rewards if r.has_state_rewards else [0]*n
        ar = r.state_action_rewards if r.has_state_action_rewards else [0]*n
        reward = [Fraction(str(s)) + Fraction(str(a))*Fraction(str(e)) for s,a,e in zip(sr,ar,exit_rates)]
    else:
        truth = stormpy.model_checking(m,prop.get_raw_formula().subformula).get_truth_values_vector()
        reward = [Fraction(int(truth[i])) for i in range(n)]
    cols, weights, ptr = [], [], [0]
    cache = {}
    for i in range(n):
        for e in rates.get_row(i):
            if e.column!=i:
                key = str(e.value)
                if key not in cache:
                    cache[key] = Fraction(key)
                cols.append(e.column)
                weights.append(cache[key])
        ptr.append(len(cols))
    Q = sparse.csr_matrix((np.fromiter(map(float, weights),float),cols,ptr),shape=(n,n))
    Q = Q - sparse.diags(np.asarray(Q.sum(axis=1)).ravel())
    step = .95 / max(1.,max(-Q.diagonal()))
    r = np.fromiter(map(float,reward),float)
    h = np.zeros(n)
    for k in range(150000):
        drift = r + Q@h
        if k%64==0 and np.ptp(drift)<1e-8:
            break
        h += step*drift - h[0]
    # Use integer dyadics, then replay from Storm's exact rates independently
    # of CUDA, libm rounding modes, and the QIR compiler.
    scale = 1<<42
    z = [int(round(x*scale)) for x in h]
    lo,hi = None,None
    for i in range(n):
        value = reward[i]+sum((weights[k]*(z[cols[k]]-z[i]) for k in range(ptr[i],ptr[i+1])),Fraction())/scale
        lo = value if lo is None else min(lo,value)
        hi = value if hi is None else max(hi,value)
    assert lo <= hi and hi-lo < Fraction(1,1000000)
    return dict(family=spec["fam"],file=path.name,source_sha256=hashlib.sha256(original).hexdigest(),
                parameters=params,property=spec["prop"],states=n,stormpy=stormpy.__version__,
                lower=str(lo),upper=str(hi),iterations=k,seconds=round(monotonic()-start,3))


if __name__ == "__main__":
    records = []
    for s in select_bias_scale_cases():
        rec = oracle(s)
        records.append(rec)
        print(json.dumps(rec),flush=True)
    Path(__file__).with_name("stationary-oracles.json").write_text(json.dumps(records,indent=2)+"\n")
