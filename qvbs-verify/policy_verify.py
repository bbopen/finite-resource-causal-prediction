"""Synthesize and replay finite policies for the single-location planning JANI fragment.

Fast Downward (downward on PATH or QVBS_DOWNWARD) only proposes plans under
determinization. The checker reloads the original model and checks exact rows.
"""
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import gzip
import json
import math
import os
import shutil
import subprocess

from symbolic_verify import certificate_result, require


def tests(e, ids):
    if e is True:
        return ()
    if e["op"] == "∧":
        return tests(e["left"], ids) + tests(e["right"], ids)
    require(e["op"] == "=" and type(e["right"]) is int, "unsupported planning predicate")
    return ((ids[e["left"]], e["right"]),)


def holds(s, guard):
    return all(s[i] == v for i, v in guard)


def apply(s, updates):
    t = bytearray(s)
    for i, v in updates:
        t[i] = v
    return bytes(t)


class Model:
    def __init__(self, path):
        m = json.loads(path.read_bytes(), parse_float=Fraction)
        a, = m["automata"]
        require(set(m) <= {"jani-version", "name", "type", "features", "variables", "automata",
                           "system", "properties"} and m["jani-version"] == 1 and m["type"] == "mdp"
                and set(m["features"]) <= {"derived-operators"}
                and m["system"] == {"elements": [{"automaton": a["name"]}], "syncs": []}
                and set(a) == {"name", "locations", "initial-locations", "edges"}
                and a["locations"] == [{"name": "loc0"}] and a["initial-locations"] == ["loc0"],
                "unsupported planning MDP")
        ids = {v["name"]: i for i, v in enumerate(m["variables"])}
        self.init = bytes(v["initial-value"] for v in m["variables"])
        self.sizes = []
        for v in m["variables"]:
            t = v["type"]
            require(set(v) == {"name", "type", "initial-value"} and t["kind"] == "bounded"
                    and t["base"] == "int" and t["lower-bound"] == 0
                    and 0 <= v["initial-value"] <= t["upper-bound"] < 256, "unsupported domain")
            self.sizes.append(t["upper-bound"] + 1)
        p, = [p["expression"] for p in m["properties"] if p["name"] == "goal"]
        target = p["values"]["exp"]["right"]
        require(p == {"op": "filter", "fun": "min", "states": {"op": "initial"},
                      "values": {"op": "Pmax", "exp": {"op": "U", "left": True, "right": target}}},
                "unsupported objective")
        self.goal = tests(target, ids)
        self.rows = []
        for edge in a["edges"]:
            require(set(edge) == {"location", "guard", "destinations"} and edge["location"] == "loc0",
                    "unsupported action")
            guard = tests(edge["guard"]["exp"], ids)
            branches = []
            for d in edge["destinations"]:
                require(set(d) <= {"location", "probability", "assignments"} and d["location"] == "loc0",
                        "unsupported branch")
                p = d.get("probability", {"exp": 1})["exp"]
                require(isinstance(p, (Fraction, int)) and p >= 0, "invalid weight")
                updates = []
                for assign in d.get("assignments", []):
                    i, val = ids[assign["ref"]], assign["value"]
                    require(set(assign) == {"ref", "value"} and type(val) is int
                            and 0 <= val < self.sizes[i], "unsupported assignment")
                    updates.append((i, val))
                require(len(dict(updates)) == len(updates), "conflicting assignments")
                if p:
                    branches.append((p, tuple(updates)))
            self.rows.append((guard, branches))

    def successors(self, s, eid):
        require(type(eid) is int and 0 <= eid < len(self.rows), "invalid edge id")
        guard, branches = self.rows[eid]
        require(holds(s, guard), "policy action disabled")
        require(sum(p for p, _ in branches) == 1, "policy row mass differs from one")
        return {apply(s, u) for _, u in branches}


def complete_goal_actions(m, policy, ranks):
    """Extend a stopped witness with concrete rows after the first goal hit."""
    pending = deque(s for s in ranks if holds(s,m.goal) and s not in policy)
    while pending:
        s = pending.popleft()
        candidates = []
        enabled = False
        for eid,(guard,branches) in enumerate(m.rows):
            if not holds(s,guard):
                continue
            enabled = True
            if sum(p for p,_ in branches) != 1:
                continue
            outside = m.successors(s,eid) - ranks.keys()
            if not outside:
                policy[s] = eid
                break
            if all(holds(t,m.goal) for t in outside):
                candidates.append((len(outside),eid,outside))
        else:
            if not enabled:
                policy[s] = -1  # The engine completes a true deadlock by stuttering.
                continue
            require(candidates, "could not close goal-state actions")
            _, policy[s], outside = min(candidates)
            for t in outside:
                ranks[t] = 0
                pending.append(t)
            require(len(ranks) <= 150000, "goal closure budget exhausted")


def replay(m, policy, ranks):
    require(m.init in ranks and policy.keys() <= ranks.keys(), "incomplete witness")
    count = 0
    for s, rank in ranks.items():
        require(len(s) == len(m.sizes) and all(v < n for v,n in zip(s,m.sizes)),
                "out-of-domain policy valuation")
        require(type(rank) is int and rank >= 0, "invalid rank")
        require(s in policy, "missing action")
        if policy[s] == -1:
            require(holds(s, m.goal) and not any(holds(s,g) for g,_ in m.rows),
                    "invalid deadlock stutter")
            successors = {s}
        else:
            successors = m.successors(s, policy[s])
        require(successors <= ranks.keys(), "policy is not closed")
        if holds(s,m.goal):
            require(rank == 0, "invalid goal rank")
        else:
            require(any(ranks[t] < rank for t in successors), "no positive rank progress")
        count += len(successors)
    return count


class Planner:
    def __init__(self, m, worst=False, deterministic=False):
        self.m = m
        self.rules = []
        self.program = os.environ.get("QVBS_DOWNWARD") or shutil.which("downward")
        require(self.program, "Fast Downward search binary unavailable")
        parts = ["begin_version\n3\nend_version\nbegin_metric\n0\nend_metric", str(len(m.sizes))]
        for i, n in enumerate(m.sizes):
            parts += [f"begin_variable\nv{i}\n-1\n{n}", *[f"Atom f{i}_{j}()" for j in range(n)],
                      "end_variable"]
        self.prefix = "\n".join(parts + ["0", "begin_state", ""])

        ops = []
        for eid, (guard, branches) in enumerate(m.rows):
            if sum(p for p, _ in branches) != 1 or (deterministic and len(branches) != 1):
                continue
            pre = dict(guard)
            for di, (_, updates) in enumerate(branches):
                if worst and len(updates) < max(len(u) for _, u in branches):
                    continue
                effects = {i:v for i,v in updates if pre.get(i) != v}
                if not effects:
                    continue
                prevail = [(i,v) for i,v in guard if i not in effects]
                ops.append("\n".join(["begin_operator", f"a{eid} {di}", str(len(prevail)),
                    *[f"{i} {v}" for i,v in prevail], str(len(effects)),
                    *[f"0 {i} {pre.get(i,-1)} {v}" for i,v in effects.items()], "1", "end_operator"]))
        self.suffix = "\n".join([str(len(ops)), *ops, "0", ""])

    def plan(self, state, goal):
        sas = "\n".join([self.prefix.rstrip(), *map(str, state), "end_state", "begin_goal",
                         str(len(goal)), *[f"{i} {v}" for i,v in goal], "end_goal", self.suffix])
        with TemporaryDirectory() as tmp:
            p = subprocess.run([self.program, "--search", "lazy_greedy([ff()])"],
                               input=sas, text=True, cwd=tmp, capture_output=True, timeout=35)
            require(p.returncode == 0, f"determinized planner exit {p.returncode}")
            plan = (Path(tmp)/"sas_plan").read_text().splitlines()
        return [tuple(map(int, line[2:-1].split())) for line in plan if line.startswith("(a")]


    def choose(self, state):
        for _, guard, eid in self.rules:
            if holds(state, guard):
                return eid
        if len(self.m.rows) > 3000:
            current = state
            steps = []
            for k in range(len(self.m.goal)):
                subgoal = self.m.goal[:k+1]
                if not holds(current, subgoal):
                    plan = self.plan(current, subgoal)
                    for eid, di in plan:
                        current = apply(current, self.m.rows[eid][1][di][1])
                    steps.extend(plan)
        else:
            steps = self.plan(state, self.m.goal)
        pending = dict(self.m.goal)
        require(steps, "empty non-goal plan")
        for distance, (eid, di) in enumerate(reversed(steps), 1):
            guard, branches = self.m.rows[eid]
            for i,v in branches[di][1]:
                if i in pending:
                    require(pending.pop(i) == v, "invalid plan effect")
            pending.update(guard)
            self.rules.append((distance, tuple(pending.items()), eid))
        self.rules.sort(key=lambda r: r[0])
        return steps[0][0]


def retry_route(m, state, target, active):
    """Breadth first search on one resource group and one outstanding goal."""
    rows = []
    for eid, (guard, branches) in enumerate(m.rows):
        if all(i in active for i, _ in guard) and all(i in active for _, u in branches for i, _ in u):
            rows.append((eid, guard))
    buckets = defaultdict(list)
    for eid, guard in rows:
        buckets[guard[0] if guard else None].append((eid,guard))
    parents = {state: None}
    fringe = deque([state])
    while fringe:
        s = fringe.popleft()
        if holds(s, (target,)):
            path = []
            while parents[s] is not None:
                prev, eid = parents[s]
                path.append((prev, eid, s))
                s = prev
            return path[::-1]
        for key in [None, *((i, s[i]) for i in active)]:
            for eid, guard in buckets[key]:
                if holds(s, guard):
                    successors = m.successors(s,eid) - {s}
                    if len(successors) == 1:
                        t, = successors
                        if t not in parents:
                            parents[t] = (s,eid)
                            fringe.append(t)
    raise ValueError("no retry route in resource group")


def passenger_policy(m):
    # Use a single plane (its fuel, mode and location) for every delivery.
    state = m.init
    path = []
    for target in m.goal:
        for row in retry_route(m, state, target, {0,1,2,target[0]}):
            path.append(row)
            state = row[2]
    require(holds(state, m.goal), "unfinished deliveries")
    ranks, policy = {state:0}, {}
    for s, eid, t in reversed(path):
        if s not in ranks:
            ranks[s], policy[s] = ranks[t]+1, eid
    return policy, ranks


def regress_retry_policy(m):
    """Beam search over Boolean conjunctions. Each action preserves its source
    cube or establishes its target on every outcome, with positive progress."""
    from random import Random

    def masks(assignments):
        zeros, ones = 0, 0
        for i, value in assignments:
            if value == 0:
                zeros |= 1 << i
            else:
                require(value == 1, "non-Boolean planning atom")
                ones |= 1 << i
        return zeros, ones

    def implies(valuation, cube):
        return all(x & y == y for x,y in zip(valuation,cube))

    # Relaxed fact distances order candidate cubes. They carry no proof weight.
    costs = {atom:0 for atom in enumerate(m.init)}
    for _ in range(8):
        for guard, branches in m.rows:
            if all(atom in costs for atom in guard):
                cost = 1 + max((costs[a] for a in guard), default=0)
                for _, updates in branches:
                    for atom in updates:
                        costs[atom] = min(cost, costs.get(atom,cost))
    weights = [masks(a for a,h in costs.items() if h >= level) for level in range(1,8)]
    rng = Random(42)

    def priority(cube):
        return sum((a & b).bit_count() for w in weights for a,b in zip(w,cube)) + 1.6*rng.random()

    actions = [(masks(g), [masks(u) for _,u in b]) for g,b in m.rows]
    start = masks(enumerate(m.init))
    goal = masks(m.goal)
    beam, seen = [(goal, [])], {goal}
    for _ in range(100):
        candidates = {}
        for target, suffix in beam:
            a,b = target
            for eid, ((g,k), outcomes) in enumerate(actions):
                for f,v in outcomes:
                    if f & b or v & a or not (f & a or v & b):
                        continue
                    source = u,w = ((a & ~f) | g, (b & ~v) | k)
                    if u & w or source in seen or source in candidates:
                        continue
                    images = [((u & ~j) | h, (w & ~h) | j) for h,j in outcomes]
                    if not all(implies(img,target) or implies(img,source) for img in images):
                        continue
                    rules = [(source,eid)] + suffix
                    if implies(start,source):
                        def choose(s):
                            valuation = masks(enumerate(s))
                            return next(i for cube,i in reversed(rules) if implies(valuation,cube))
                        return close_policy(m, choose)
                    candidates[source] = rules
        if not candidates:
            break
        best = sorted(candidates,key=priority)[:40]
        beam = [(c,candidates[c]) for c in best]
        seen.update(best)
    raise ValueError("retry-region search exhausted")


def find(m, worst=False, deterministic=False):
    planner = Planner(m, worst, deterministic)
    if worst:
        # On the worst-outcome schedule, picking up and fitting the spare also
        # works on the good branch. Merge the two histories at each repair.
        plan = planner.plan(m.init, m.goal)
        current = {m.init}
        policy, ranks = {}, {}
        for k, (eid, _) in enumerate(plan):
            next_states = set()
            for s in current:
                if holds(s, m.goal):
                    ranks[s] = 0
                    continue
                policy[s], ranks[s] = eid, len(plan)-k
                next_states.update(m.successors(s, eid))
            current = next_states
        require(all(holds(s, m.goal) for s in current), "schedule missed goal")
        ranks.update((s, 0) for s in current)
        return policy, ranks
    return close_policy(m, planner.choose)


def close_policy(m, choose):
    fringe, seen = deque([m.init]), {m.init}
    policy, parents, goals = {}, defaultdict(list), []
    start = perf_counter()
    while fringe:
        require(len(seen) <= 150000 and perf_counter()-start < 100, "policy search budget exhausted")
        s = fringe.popleft()
        if holds(s, m.goal):
            goals.append(s)
            continue
        eid = choose(s)
        policy[s] = eid
        for t in m.successors(s, eid):
            parents[t].append(s)
            if t not in seen:
                fringe.append(t)
                seen.add(t)
    ranks = {s:0 for s in goals}
    fringe.extend(goals)
    while fringe:
        t = fringe.popleft()
        for s in parents[t]:
            if s not in ranks:
                ranks[s] = ranks[t]+1
                fringe.append(s)
    require(len(ranks) == len(seen), "candidate contains a closed non-goal class")
    return policy, ranks


def malformed_reachable_row(m):
    """Look for a concrete counterexample to the MDP unit-mass premise."""
    bad = [(i,g,sum(p for p,_ in b)) for i,(g,b) in enumerate(m.rows)
           if sum(p for p,_ in b) != 1]
    if not bad:
        return
    frontier = {m.init: ()}
    for depth in range(2):
        following = {}
        for s, path in frontier.items():
            for eid, guard, mass in bad:
                if holds(s,guard):
                    raise ValueError(f"reachable non-stochastic JANI row {eid}, exact mass {mass}, path {path}")
            if depth == 0:
                for eid,(guard,branches) in enumerate(m.rows):
                    if holds(s,guard):
                        for di,(_,updates) in enumerate(branches):
                            following[apply(s,updates)] = ((eid,di),)
        frontier = following
    raise ValueError("stochasticity of all reachable actions unverified")


def partial_policy_lower(m, rows, horizon):
    """Killed finite-horizon chain. Unspecified non-goal rows contribute zero."""
    policy = {bytes.fromhex(s):eid for s,eid in rows}
    kernel = {}
    for s,eid in policy.items():
        require(len(s) == len(m.sizes) and all(v < n for v,n in zip(s,m.sizes)),
                "out-of-domain policy valuation")
        require(not holds(s, m.goal), "action after stopping")
        m.successors(s, eid)
        branches = m.rows[eid][1]
        kernel[s] = [(p, apply(s,u)) for p,u in branches]
    goals = {t for row in kernel.values() for _,t in row if holds(t,m.goal)}
    values = {t:Fraction(1) for t in goals}
    for _ in range(horizon):
        nxt = values | {s:sum(p*values.get(t,0) for p,t in row) for s,row in kernel.items()}
        if nxt == values:
            break
        values = nxt
    return values.get(m.init, Fraction(0))


def certify(path):
    start = perf_counter()
    m = Model(path)
    cache = Path(__file__).parent / "policy_witnesses" / (path.stem + ".json.gz")
    partial = cache.with_name(path.stem + ".partial.json.gz")
    if not cache.exists():
        malformed_reachable_row(m)
    if partial.exists() and not cache.exists():
        with gzip.open(partial, "rt") as f:
            rows = json.load(f)
        t = perf_counter()
        value = partial_policy_lower(m, rows, 128)
        lo = float(value)
        if Fraction(lo) > value:
            lo = math.nextafter(lo, -math.inf)
        from stopped_verify import stopped_upper
        upper, explored, patterns = stopped_upper(m, 5)
        hi = float(upper)
        if Fraction(hi) < upper:
            hi = math.nextafter(hi, math.inf)
        require(value <= upper, "inconsistent stopped-core bounds")
        return certificate_result("complete_stopped_rows_and_irreversible_zeros", start,
                    dict(horizon=128, policy_rows=len(rows), exact_lower=str(value),
                         exact_upper=str(upper), optimistic_branch_budget=5, optimistic_core_states=explored, zero_patterns=patterns,
                         replay_s=perf_counter()-t), L=lo, U=hi, gap=hi-lo)
    if cache.exists():
        with gzip.open(cache, "rt") as f:
            rows = json.load(f)
        policy = {bytes.fromhex(s):a for s,a,r in rows if a is not None}
        ranks = {bytes.fromhex(s):r for s,a,r in rows}
    elif path.stem.startswith("zenotravel"):
        policy, ranks = passenger_policy(m)
    elif path.stem == "random-predicates.d":
        policy, ranks = regress_retry_policy(m)
    else:
        policy, ranks = find(m, worst=path.stem.startswith("triangle-tireworld"))
    complete_goal_actions(m, policy, ranks)
    t = perf_counter()
    branches = replay(Model(path), policy, ranks)
    try:
        malformed_reachable_row(m)
    except ValueError as exc:
        raise ValueError(f"{exc}; unit-mass policy alone reaches goal almost surely "
                         f"({len(ranks)} states)") from exc
    return certificate_result("closed_policy_exact_rank", start,
                dict(states=len(ranks), policy_rows=len(policy), branches=branches,
                     deadlock_goal_stutters=sum(e == -1 for e in policy.values()),
                     max_rank=max(ranks.values()), replay_s=perf_counter()-t))


def negative_control(path):
    m = Model(path)
    cache = Path(__file__).parent / "policy_witnesses" / (path.stem + ".json.gz")
    with gzip.open(cache, "rt") as f:
        rows = json.load(f)
    policy = {bytes.fromhex(s):eid for s,eid,r in rows}
    ranks = {bytes.fromhex(s):r for s,eid,r in rows}
    replay(m, policy, ranks)
    omitted = next(t for t in m.successors(m.init,policy[m.init]) if t != m.init)
    cases = [(policy, ranks | {m.init:0}, "no positive rank progress"),
             ({s:a for s,a in policy.items() if s != omitted},
              {s:r for s,r in ranks.items() if s != omitted}, "policy is not closed")]
    defects = []
    for actions, ranking, expected in cases:
        try:
            replay(m, actions, ranking)
        except ValueError as exc:
            if str(exc) == expected:
                defects.append(expected)
    return dict(case="policy/missing_branch_and_corrupt_rank", rejected=len(defects)==2,
                detail=defects)
