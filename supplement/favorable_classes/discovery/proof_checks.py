"""Check the parameterized mass invariant and exact three-cell quantized solver."""
import sys, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'local'))
from check import run
out={}
for name in ('horn_mass','influence_budget','three_cell','three_cell_attained_counterexample'):
    path=HERE/'smt'/(name+'.smt2')
    record=run(path)
    assert record['result']==('sat' if 'counterexample' in path.name else 'unsat')
    out[path.stem]=record
(HERE/'z3_results.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v['result'] for k,v in out.items()})
