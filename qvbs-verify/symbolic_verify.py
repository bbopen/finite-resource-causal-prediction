"""Factored, bounded-step policy certificates for asynchronous integer JANI MDPs.

Region zero is the goal. Every other region is an all-support predecessor
of a lower region. Overlaps use the least region index as memoryless rank.
"""
import json
import math
import operator
from functools import cache, reduce
from fractions import Fraction
from time import perf_counter


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def node(op, a, b):
    if op in ("∧", "∨"):
        identity = op == "∧"
        if a is identity or a == b:
            return b
        if b is identity:
            return a
        if a is (not identity) or b is (not identity):
            return not identity
    elif type(a) is int and type(b) is int:
        return {"=": a == b, "≠": a != b, "<": a < b, "≤": a <= b,
                "max": max(a, b)}[op]
    elif a == b and op in ("=", "≠", "<", "≤", "max"):
        return a if op == "max" else op in ("=", "≤")
    return (op, a, b)


def formula(e):
    if isinstance(e, dict):
        require(set(e) == {"op", "left", "right"} and e["op"] in
                ("∧", "∨", "=", "≠", "<", "≤", "max"), "unsupported expression")
        return node(e["op"], formula(e["left"]), formula(e["right"]))
    require(type(e) in (str, int, bool), "unsupported literal")
    return e


def substitute(e, updates):
    if isinstance(e, tuple):
        return node(e[0], substitute(e[1], updates), substitute(e[2], updates))
    return updates.get(e, e) if isinstance(e, str) else e


def model(path):
    m = json.loads(path.read_text(), parse_float=Fraction)
    require(m["type"] == "mdp" and m["jani-version"] == 1 and
            set(m.get("features", [])) <= {"derived-operators"} and
            m.get("restrict-initial", {"exp": True}) == {"exp": True}, "unsupported MDP")
    automata = m["automata"]
    require(m["system"] == {"elements": [{"automaton": a["name"]} for a in automata]}
            and len({a["name"] for a in automata}) == len(automata), "non-interleaving system")
    for a in automata:
        require(a["locations"] == [{"name": "l"}] and a["initial-locations"] == ["l"]
                and not a.get("variables") and "restrict-initial" not in a, "unsupported automaton")
    p, = [p["expression"] for p in m["properties"] if p["name"] == "live"]
    until = p["values"]["exp"]
    require(p == {"op": "filter", "fun": "values", "states": {"op": "initial"},
                  "values": {"op": "Pmax", "exp": {"op": "U", "left": True,
                                                    "right": until["right"]}}}, "unsupported objective")
    bounds, init = {}, {}
    for v in m["variables"]:
        t = v["type"]
        lo, hi = t["lower-bound"], t["upper-bound"]
        require(t["base"] == "int" and t["kind"] == "bounded" and
                set(v) == {"name", "type", "initial-value"} and
                v["name"] not in init and lo <= v["initial-value"] <= hi, "unsupported variable")
        bounds[v["name"]] = lo, hi
        init[v["name"]] = v["initial-value"]
    return automata, until["right"], bounds, init


def predecessor(edge, target, bounds):
    require(set(edge) == {"location", "guard", "destinations"} and edge["location"] == "l",
            "unsupported action")
    result = formula(edge["guard"]["exp"])
    total = Fraction(0)
    for d in edge["destinations"]:
        require(set(d) <= {"location", "assignments", "probability"} and d["location"] == "l",
                "unsupported destination")
        prob = d.get("probability", {"exp": 1})["exp"]
        require(isinstance(prob, (int, Fraction)) and prob >= 0, "invalid branch")
        total += prob
        if not prob:
            continue
        updates = {}
        for a in d.get("assignments", []):
            k = a["ref"]
            require(set(a) == {"ref", "value"} and k not in updates, "unsupported update")
            updates[k] = formula(a["value"])
            lo, hi = bounds[k]
            result = node("∧", result, node("∧", node("≤", lo, updates[k]), node("≤", updates[k], hi)))
        result = node("∧", result, substitute(target, updates))
    require(total == 1, "non-stochastic action")
    return result


def build(m):
    automata, goal, bounds, init = m
    regions, actions = [formula(goal)], []
    # Follow the enter, request draw, draw, enter-critical schedule of process one.
    for edge in (3, 2, 1, 0):
        regions.append(predecessor(automata[0]["edges"][edge], regions[-1], bounds))
        actions.append((0, edge))
    return regions, actions


class DecisionDiagram:
    """Reduced ordered multi-valued decision diagrams with exact integer leaves."""

    def __init__(self, bounds):
        self.names = list(bounds)
        self.index = {k:i for i,k in enumerate(self.names)}
        self.domains = [range(lo,hi+1) for lo,hi in bounds.values()]
        self.nodes = []
        self.table = {}
        self.memo = {}
        self.vars = {k:self.branch(i, tuple(self.leaf(v) for v in self.domains[i]))
                     for i,k in enumerate(self.names)}

    def intern(self, key):
        if key not in self.table:
            self.table[key] = len(self.nodes)
            self.nodes.append(key)
        return self.table[key]

    def leaf(self, value):
        return self.intern((len(self.names), int(value)))

    def branch(self, i, children):
        return children[0] if len(set(children)) == 1 else self.intern((i,children))

    def apply(self, op, left, right):
        key = op,left,right
        if key in self.memo:
            return self.memo[key]
        li,lc = self.nodes[left]
        ri,rc = self.nodes[right]
        i = min(li,ri)
        if i == len(self.names):
            ops = {"=": operator.eq, "≠": operator.ne, "<": operator.lt, "≤": operator.le,
                   "∧": operator.and_, "∨": operator.or_, "max": max}
            out = self.leaf(ops[op](lc,rc))
        else:
            out = self.branch(i, tuple(self.apply(op,lc[j] if li==i else left,
                                                  rc[j] if ri==i else right)
                                       for j in range(len(self.domains[i]))))
        self.memo[key] = out
        return out

    def expr(self, expr, env):
        if isinstance(expr, dict):
            op,a,b = expr["op"],expr["left"],expr["right"]
        elif isinstance(expr,tuple):
            op,a,b = expr
        elif isinstance(expr,str):
            return env[expr]
        else:
            return self.leaf(expr)
        return self.apply(op,self.expr(a,env),self.expr(b,env))

    def at(self, root, init):
        i,c = self.nodes[root]
        while i < len(self.names):
            i,c = self.nodes[c[init[self.names[i]]-self.domains[i].start]]
        return c

    def size(self, roots):
        pending, visited = list(roots), set()
        while pending:
            n = pending.pop()
            if n not in visited:
                visited.add(n)
                i,children = self.nodes[n]
                if i < len(self.names):
                    pending.extend(children)
        return len(visited)

    def count(self, root):
        sizes = [len(d) for d in self.domains]

        @cache
        def visit(n, level):
            i,children = self.nodes[n]
            factor = math.prod(sizes[level:i])
            if i == len(sizes):
                return factor * children
            return factor * sum(visit(child,i+1) for child in children)
        return visit(root,0)


def replay(m, witness):
    automata, raw_goal, bounds, init = m
    regions, actions = witness
    dd = DecisionDiagram(bounds)
    roots = [dd.expr(r,dd.vars) for r in regions]
    require(len(roots) == len(actions)+1 and roots[0] == dd.expr(raw_goal,dd.vars),
            "invalid rank zero")
    require(dd.at(roots[-1],init) == 1, "initial valuation outside top region")
    for i,(ai,ei) in enumerate(actions,1):
        e = automata[ai]["edges"][ei]
        require(set(e) == {"location","guard","destinations"} and e["location"] == "l",
                "unsupported policy edge")
        guard = dd.expr(e["guard"]["exp"],dd.vars)

        def covers(predicate):
            return dd.apply("∧",roots[i],predicate) == roots[i]

        require(covers(guard), "rank contains a disabled action")
        total = Fraction(0)
        for d in e["destinations"]:
            require(set(d) <= {"location","probability","assignments"} and d["location"] == "l",
                    "unsupported branch")
            p = d.get("probability",{"exp":1})["exp"]
            require(isinstance(p,(int,Fraction)) and p >= 0, "invalid probability")
            total += p
            if not p:
                continue
            updates = {}
            for a in d.get("assignments",[]):
                k = a["ref"]
                require(set(a) == {"ref","value"} and k not in updates, "unsupported update")
                v = dd.expr(a["value"],dd.vars)
                lo,hi = bounds[k]
                require(covers(dd.apply("≤",dd.leaf(lo),v)) and covers(dd.apply("≤",v,dd.leaf(hi))),
                        "successor outside variable domain")
                updates[k] = v
            image_test = dd.expr(regions[i-1],dd.vars | updates)
            require(covers(image_test), "positive successor misses lower rank")
        require(total == 1,"non-stochastic action")
    invariant = reduce(lambda a,b:dd.apply("∨",a,b),roots)
    return dict(decision_diagram_nodes=dd.size(roots), invariant_valuations=dd.count(invariant))


def certificate_result(method, start, witness, **metrics):
    return dict(method=method, certified=True, L=1, U=1, gap=0, L_esc=0, U_esc=0,
                is_inf=False, t_total_s=perf_counter()-start, t_explore_s=None, t_solve_s=None,
                mem_mb=None, states=None, transitions=None, actions=None, witness=witness) | metrics


def certify(path):
    start = perf_counter()
    w = build(model(path))
    t = perf_counter()
    metrics = replay(model(path), w)
    elapsed = perf_counter() - t
    dag = set()

    def visit(n):
        if isinstance(n, tuple) and n not in dag:
            dag.add(n)
            visit(n[1])
            visit(n[2])
    for region in w[0]:
        visit(region)
    return certificate_result("symbolic_all_support_predecessor", start,
                              dict(regions=len(w[0]), operator_nodes=len(dag),
                                   action_schedule=w[1], replay_s=elapsed, **metrics))


def negative_control(path):
    m = model(path)
    w = build(m)
    replay(m, w)
    w[0][-1] = True
    try:
        replay(m, w)
    except ValueError as exc:
        return dict(case="rabin/corrupted_rank", rejected=True, detail=str(exc))
    return dict(case="rabin/corrupted_rank", rejected=False)
