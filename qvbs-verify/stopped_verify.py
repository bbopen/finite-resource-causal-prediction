"""Upper reachability witnesses on a stopped core with exact planning rows."""
from collections import deque
from fractions import Fraction
from policy_verify import apply, holds
from symbolic_verify import require


def irreversible_patterns(m):
    """Project the goal backwards on each coordinate while an irreversible flag is set."""
    rows = [(dict(g), [(p, dict(u)) for p, u in r]) for g, r in m.rows]
    patterns = []
    for flag in range(len(m.sizes)):
        # Only absent updates or writes of one preserve the slice flag=1.
        if any(u.get(flag, 1) != 1 for _, r in rows for _, u in r):
            continue
        for j, target in m.goal:
            reach = {target}
            while True:
                before = len(reach)
                for g, r in rows:
                    if g.get(flag, 1) != 1:
                        continue
                    if any(u.get(j) in reach for _, u in r):
                        reach.update([g[j]] if j in g else range(m.sizes[j]))
                if len(reach) == before:
                    break
            if len(reach) < m.sizes[j]:
                patterns.append((flag, j, frozenset(reach)))
    return patterns


def enabled_index(m):
    """Intersection of per-variable masks returns every satisfied conjunction."""
    all_actions = (1 << len(m.rows)) - 1
    masks = [[all_actions] * n for n in m.sizes]
    for a,(g,_) in enumerate(m.rows):
        for i,value in g:
            for k in range(m.sizes[i]):
                if k != value:
                    masks[i][k] &= ~(1 << a)
    def actions(s):
        bits = all_actions
        for v,entries in zip(s,masks):
            bits &= entries[v]
        while bits:
            first = bits & -bits
            yield first.bit_length() - 1
            bits ^= first
    return actions


def stopped_upper(m, budget):
    patterns = irreversible_patterns(m)
    flags_by_goal = {}
    for i,j,permitted in patterns:
        table = flags_by_goal.setdefault(j,[0]*m.sizes[j])
        for x in range(m.sizes[j]):
            if x not in permitted:
                table[x] |= 1<<i
    tests = tuple(flags_by_goal.items())
    def dead(s):
        bits = 0
        for j,table in tests:
            bits |= table[s[j]]
        while bits:
            first = bits & -bits
            if s[first.bit_length()-1] == 1:
                return True
            bits ^= first
        return False
    actions = enabled_index(m)
    # Budget counts branches beyond the first in each nontrivial row. The
    # boundary is optimistic; branch ordering affects precision only.
    zero, one = 0, 1
    ids = {}
    core = []
    def intern(s, k):
        if holds(s, m.goal):
            return one
        if dead(s):
            return zero
        if k < 0:
            return one
        key = (s, k)
        if key not in ids:
            ids[key] = len(core) + 2
            core.append(key)
        return ids[key]
    start = intern(m.init, budget)
    all_rows = [[], []]
    enumerated = []
    for s,k in core:
        enabled = []
        mask = 0
        for eid in actions(s):
            mask |= 1 << eid
            branches = m.rows[eid][1]
            require(sum(p for p,_ in branches) == 1, "non-stochastic core row")
            enabled.append([(p, intern(apply(s,u), k-int(i>0))) for i,(p,u) in enumerate(branches)])
        enumerated.append(mask)
        all_rows.append(enabled)
    # Reverse worklist from the constant terminals. Exact stabilization is
    # followed by a separate complete-action supersolution check.
    parents = [set() for _ in all_rows]
    for i,rows in enumerate(all_rows):
        for row in rows:
            for _,t in row:
                parents[t].add(i)
    v = [Fraction(0)] * len(all_rows)
    v[one] = Fraction(1)
    pending = set(parents[one])
    queue = deque(pending)
    while queue:
        i = queue.popleft()
        pending.remove(i)
        value = max(sum(p*v[t] for p,t in row) for row in all_rows[i])
        if value > v[i]:
            v[i] = value
            for j in parents[i] - pending:
                queue.append(j)
                pending.add(j)
    # Replay enabled actions and successors from the source model.
    for i,(s,k) in enumerate(core,2):
        if v[i] == 1:
            continue  # All source rows are normalized and all successor values are at most one.
        check_actions(m,s,enumerated[i-2],v[i],lambda t,b: v[intern(t,k-int(b>0))],actions(s))
    return v[start], len(core), len(patterns)


def check_actions(m, s, action_mask, bound, successor_value, expected=None):
    if expected is None:
        expected = (a for a,(g,_) in enumerate(m.rows) if holds(s,g))
    seen = 0
    for a in expected:
        require(action_mask & (1<<a), "omitted enabled action")
        seen |= 1<<a
        row = m.rows[a][1]
        require(sum(p for p,_ in row) == 1 and
                sum(p*successor_value(apply(s,u),b) for b,(p,u) in enumerate(row)) <= bound,
                "escaping or overweight row")
    require(action_mask == seen, "disabled extra action")
