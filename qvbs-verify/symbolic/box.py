"""Rebuild a one-truck delivery policy and check closure and ranks."""
if not __debug__:
    raise RuntimeError("run replay with Python assertions enabled")
import sys, gzip, json
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict, deque
ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT))
from policy_verify import Model, replay, complete_goal_actions, close_policy, holds, require
from stopped_verify import enabled_index

def check_block(m, facts):
    require(all(atom in facts for atom in enumerate(m.init)), "initial fact omitted")
    for g,row in m.rows:
        if sum(p for p,u in row)==1 and set(g)<=facts:
            require(all(set(u)<=facts for p,u in row), "unit row escapes invariant")
    require(bool(set(m.goal)-facts), "goal not excluded")

def unit_obstruction(m):
    facts=set(enumerate(m.init))
    while True:
        n=len(facts)
        for g,row in m.rows:
            if sum(p for p,u in row)==1 and set(g)<=facts:
                for p,u in row: facts.update(u)
        if n==len(facts):break
    check_block(m,facts)
    print("unit relaxation",len(facts),"unreachable goal atoms",sorted(set(m.goal)-facts))
    return facts

def routes(m):
    tables={}
    for j,target in m.goal:
        actions=[(a,g,row) for a,(g,row) in enumerate(m.rows)
                 if all(i in (0,j) for i,v in g) and all(i in (0,j) for p,u in row for i,v in u)]
        parents=defaultdict(list)
        for x in range(m.sizes[0]):
            for b in range(m.sizes[j]):
                s={0:x,j:b}
                for a,g,row in actions:
                    if all(s[i]==v for i,v in g):
                        for p,u in row:
                            t=s|dict(u)
                            parents[t[0],t[j]].append(((x,b),a))
        fringe=deque((x,target) for x in range(m.sizes[0]))
        seen=set(fringe)
        while fringe:
            t=fringe.popleft()
            for s,a in parents[t]:
                if s not in seen:
                    tables[j,s]=a
                    seen.add(s)
                    fringe.append(s)
    def choose(s):
        j=next(j for j,v in m.goal if s[j]!=v)
        return tables[j,(s[0],s[j])]
    return close_policy(m,choose)

def run(tag):
    m=Model(ROOT/'cache/mdp/boxworld'/f'boxworld.{tag}.jani')
    from collections import Counter
    bad=Counter(sum(p for p,u in row) for g,row in m.rows if sum(p for p,u in row)!=1)
    print(tag,"bad rows by exact mass",bad)
    from policy_verify import malformed_reachable_row
    try:malformed_reachable_row(m)
    except ValueError as exc:
        require('reachable non-stochastic JANI row' in str(exc),'missing reachable malformed row');print(exc)
    else:raise RuntimeError("expected malformed input")
    if tag=='20-20':
        facts=unit_obstruction(m)
        try: check_block(m,facts|set(m.goal))
        except ValueError: pass
        else: raise RuntimeError("bad obstruction accepted")
    else:
        rows=json.load(gzip.open(ROOT/'policy_witnesses/boxworld.10-5.json.gz'))
        policy={bytes.fromhex(s):a for s,a,r in rows if a is not None}
        ranks={bytes.fromhex(s):r for s,a,r in rows}
        complete_goal_actions(m,policy,ranks)
        print("strict unit witness",len(ranks),replay(m,policy,ranks))
    # The rational center provides a simplex-feasibility witness. Every possible
    # interval outcome has positive lower probability, even under adaptive choices.
    eps=F(1,10**6)
    raw=json.loads((ROOT/'cache/mdp/boxworld'/f'boxworld.{tag}.jani').read_text(),parse_float=F)
    delta=1
    for edge in raw['automata'][0]['edges']:
        for d in edge['destinations']:
            require(d.get('probability',{'exp':1})['exp']>eps,"interval support changes")
    for a,(g,row) in enumerate(m.rows):
        fixed=[]
        for p,u in row:
            q=F(p).limit_denominator(15)
            require(abs(q-p)<=eps and p>eps,"invalid row reconstruction")
            delta=min(delta,p-eps)
            fixed.append((q,u))
        require(sum(q for q,u in fixed)==1,"empty simplex")
        m.rows[a]=(g,fixed)
    wpath=ROOT/'symbolic'/f'boxworld-{tag}.policy.gz'
    if '--synthesize' in sys.argv:
        policy,ranks=routes(m)
        complete_goal_actions(m,policy,ranks)
        data=[[s.hex(),policy[s],ranks[s]] for s in sorted(ranks)]
        wpath.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    else:
        data=json.loads(gzip.decompress(wpath.read_bytes()))
        policy={bytes.fromhex(s):a for s,a,r in data}
        ranks={bytes.fromhex(s):r for s,a,r in data}
        require(len(policy)==len(data),'duplicate policy state')
    print("reconstructed and interval rows",len(ranks),replay(m,policy,ranks),"rank",max(ranks.values()),"uniform floor",delta)
    ranks[m.init]=0
    try:replay(m,policy,ranks)
    except ValueError:print("corrupted rank rejected")
    else:raise RuntimeError("bad rank accepted")
for tag in ['10-5','20-20']: run(tag)
