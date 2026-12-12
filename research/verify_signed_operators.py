"""Run with python3.12 verify_signed_operators.py. No optional dependencies.

All structural comparisons use Fraction. Only the exponential-series and
softmax implementation cross-checks use floating point, with explicit tolerances.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, factorial

checks = Counter()


def check(group, condition):
    if not condition:
        raise AssertionError(group)
    checks[group] += 1


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def matvec(a, x):
    return tuple(dot(row, x) for row in a)


def transpose(a):
    return tuple(zip(*a))


def multiply(a, b):
    return tuple(tuple(dot(row, col) for col in transpose(b)) for row in a)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def norm1(x):
    return sum(map(abs, x))


def norminf(a):
    return max(map(norm1, a))


def radius(w, q, k=16):
    weights = sorted(map(abs, w), reverse=True)
    return sum(weights[q:]) + sum(weights[:q]) / F(k)


def signed_adjoint():
    p = ((F(3, 4), F(3, 4), 0), (-F(3, 4), -F(1, 2), 0), (0, 0, 0))
    t = transpose(p)
    c = (1, 0, F(1, 4))
    w = (F(8, 5), F(4, 5), F(1, 4))
    check("block", sub(w, matvec(t, w)) == c)
    check("block", norminf(multiply(p, p)) == F(1, 2))
    check("block", min(norm1(row) for row in p[:2]) == F(5, 4))
    check("block", norminf(p) == F(3, 2))
    positive = [tuple(max(a, 0) for a in row) for row in p]
    negative = [tuple(max(-a, 0) for a in row) for row in p]
    lift = [a + b for a, b in zip(positive, negative)]
    lift += [b + a for a, b in zip(positive, negative)]
    goal = (2, -3, 1)
    signed = matvec(p, goal)
    check("lift", matvec(lift, goal + tuple(-x for x in goal))
          == signed + tuple(-x for x in signed))
    positive_seed = (1, 1, 0) * 2
    for n in range(1, 10):
        positive_seed = matvec(lift, positive_seed)
        check("lift", min(positive_seed[:2]) >= F(5, 4)**n)

    check("read threshold", (radius(w, 1), radius(w, 2)) == (F(23, 20), F(2, 5)))
    approx = (0, 0, 0)
    for blocks in range(1, 9):
        residual = add(c, sub(matvec(t, approx), approx))
        approx = add(approx, add(residual, matvec(t, residual)))
        residual = add(c, sub(matvec(t, approx), approx))
        # ||I+T||_1 = ||I+P||_infty
        eps = F(5) * norm1(residual)
        check("block", norm1(sub(w, approx)) <= eps)
        for q in range(4):
            check("read threshold", abs(radius(w, q) - radius(approx, q)) <= eps)
        if blocks == 8:
            check("read threshold", radius(approx, 2) + eps <= F(1, 2)
                  < radius(approx, 1) - eps)
            print(f"8 blocks: E2 upper={float(radius(approx, 2)+eps):.8f}, "
                  f"E1 lower={float(radius(approx, 1)-eps):.8f}")
        for e in product((-1, 0, 1), repeat=3):
            defect = sub(e, matvec(p, e))
            check("transport", dot(c, e) == dot(approx, defect) + dot(residual, e))
            check("transport", abs(dot(c, e)) <= dot(tuple(map(abs, approx)),
                  tuple(map(abs, defect))) + norm1(residual))

    # Independent plan enumeration with nonuniform noise and radii.
    for a in product((-2, 0, 1), repeat=3):
        R, noise = (1, 2, 3), (F(1, 2), 4, 0)
        gain = [abs(ai) * max(0, ri-ni) for ai, ri, ni in zip(a, R, noise)]
        prior = dot(tuple(map(abs, a)), R)
        for q in range(4):
            plans = (prior - F(15, 16) * sum(gain[i] for i in S)
                     for S in combinations(range(3), q))
            check("read threshold", min(plans)
                  == prior - F(15, 16) * sum(sorted(gain, reverse=True)[:q]))
    # A weighted norm can succeed when the unweighted row test fails.
    scale = ((4, 0), (0, 1))
    inv = ((F(1, 4), 0), (0, 1))
    q = ((0, F(1, 2)), (F(1, 4), 0))
    p2 = multiply(multiply(scale, q), inv)
    check("transforms", norminf(p2) == 2 and norminf(q) == F(1, 2))
    for f in product((-1, 1), repeat=2):
        check("transforms", matvec(inv, matvec(p2, f)) == matvec(q, matvec(inv, f)))
    # SPD A=[[2,1],[1,2]], G=I/2, ||I-GAG'||inf=3/4.
    ai = ((F(2, 3), F(-1, 3)), (F(-1, 3), F(2, 3)))
    for d, s in product(product((-1, 0, 1), repeat=2), repeat=2):
        check("energy", dot(s, matvec(ai, d))**2 <= dot(s, s) * dot(d, d))
    # P=[ [0,1],[-1/4,0] ], H=diag(1,4), P'HP=H/4.
    rot = ((0, 1), (-F(1, 4), 0))
    H = ((1, 0), (0, 4))
    check("energy", multiply(multiply(transpose(rot), H), rot)
          == ((F(1, 4), 0), (0, 1)))
    # Exact 3-layer backward composition and independent nonlinear slack.
    layers = (((1, 1), (1, -1)), ((1, 1), (-1, 1)), ((1, -1),))
    row = multiply(multiply(layers[2], layers[1]), layers[0])[0]
    for f in product((-1, 0, 1), repeat=2):
        y = matvec(layers[0], f)
        for xi in product((-F(1, 4), F(1, 4)), repeat=2):
            out = matvec(layers[2], add(matvec(layers[1], y), xi))[0]
            check("affine composition", abs(out-dot(row, f)) <= F(1, 2))
    mu_t = 0.25
    # Tails of exp(-mu*t) exp(mu*t*B) for B with B^2=-I.
    from math import cos, sin
    exact = (exp(-mu_t)*cos(mu_t), exp(-mu_t)*sin(mu_t))
    for k in range(6):
        terms = [exp(-mu_t) * mu_t**j / factorial(j) for j in range(k+1)]
        real = sum((-1)**(j//2)*terms[j] for j in range(0, k+1, 2))
        imag = sum((-1)**(j//2)*terms[j] for j in range(1, k+1, 2))
        check("ODE remainder", abs(exact[0]-real)+abs(exact[1]-imag)
              <= 1-sum(terms)+1e-15)


def reach_and_switches():
    # A scalar rotation by a half-turn per step with one frozen or two fresh loads.
    r = F(-3, 4)
    for horizon in range(1, 9):
        coefficients = [r**j for j in range(horizon)]
        fresh = max(dot(coefficients, u) for u in product((-1, 1), repeat=horizon))
        frozen = max(sum(coefficients)*u for u in (-1, 1))
        check("reachability", fresh == norm1(coefficients))
        check("reachability", frozen == abs(sum(coefficients)))
        if horizon > 1:
            check("reachability", fresh > frozen)
        for alphabet in ((0, 1), (-1, 1)):
            for budget in range(horizon):
                table = {(b, s): b * coefficients[0] for b in alphabet for s in range(budget+1)}
                for value in coefficients[1:]:
                    next_table = {}
                    for (b, s), same in table.items():
                        other = sum(alphabet)-b
                        best = max(same, table[(other,s-1)]) if s else same
                        next_table[(b,s)] = value*b+best
                    table = next_table
                brute = max(dot(coefficients, word) for word in product(alphabet, repeat=horizon)
                            if sum(a!=b for a,b in zip(word,word[1:]))<=budget)
                check("switch constraint", max(table[(b,budget)] for b in alphabet) == brute)


def delayed_paths():
    length = 12
    fronts = []
    for sign in (-1, 1):
        # Backward graph carries coefficients from root to shared source.
        frontier = {0: 1}
        trace = [frontier]
        for depth in range(1, length+1):
            nxt = Counter()
            for node, mass in frontier.items():
                if depth == 1:
                    nxt[1] += 2*mass
                    nxt[-1] += 2*mass
                elif depth < length:
                    nxt[(depth if node > 0 else -depth)] += 2*mass
                else:
                    nxt[length] += 2*mass*(sign if node < 0 else 1)
            frontier = dict(nxt)
            trace.append(frontier)
        fronts.append(trace)
    check("delay", fronts[0][:-1] == fronts[1][:-1])
    check("delay", fronts[0][-1][length] == 0)
    check("delay", fronts[1][-1][length] == 2**(length+1))
    check("delay", 2*fronts[0][-2][length-1] == 2**length)


def cheb(n, x):
    a, b = 1, x
    for _ in range(n):
        a, b = b, 2*x*b-a
    return a


def kernel(r, x, n):
    return tuple(r**j * cheb(j, x) for j in range(n))


def temporal_support():
    n = 6
    params = [(F(1, 4), F(-1)), (F(1, 2), F(-1)), (F(1, 3), F(3, 5)),
              (F(1, 4), F(0)), (F(1, 2), F(0))]
    profiles = [kernel(r, x, n) for r, x in params]
    for (r, x), g in zip(params, profiles):
        check("oscillator", all(g[j+2] == 2*r*x*g[j+1]-r*r*g[j] for j in range(n-2)))
    for alphabet in ((0, 1), (-1, 1)):
        def support(a):
            return max(a*symbol for symbol in alphabet)
        words = list(product(alphabet, repeat=n))
        for a, b in product(profiles, repeat=2):
            for m in range(n+1):
                fibers = defaultdict(list)
                for word in words:
                    fibers[word[:m]].append((dot(a, word), dot(b, word)))
                brute = max(max(z[0] for z in vals)-min(z[1] for z in vals)
                            for vals in fibers.values())
                width = sum(support(x-y) for x, y in zip(a[:m], b[:m]))
                width += sum(support(x)+support(-y) for x, y in zip(a[m:], b[m:]))
                check("suffix fibers", width == brute)
        for x in (-1, F(0), F(3, 5)):
            family = [kernel(r, x, n) for r in (F(1, 4), F(3, 8), F(1, 2))]
            widths = [sum(support(u-v) for u, v in zip(a, b))
                      for a, b in product(family, repeat=2)]
            d = sub(family[-1], family[0])
            check("damping diameter", max(widths) ==
                  max(sum(map(support, d)), sum(support(-v) for v in d)))
        # Symmetric frequency endpoints agree, midpoint differs at lag one.
        check("frequency alias", kernel(F(1, 4), F(0), n) != kernel(F(1, 4), F(1), n))
    h, ell = F(1, 2), F(1, 4)
    for binary in (True, False):
        exact = ((h/(1-h*h)-ell/(1-ell*ell)) if binary
                 else h/(1-h)-ell/(1-ell))
        truncated = sum(h**j-ell**j for j in range(1, 40) if j%2 or not binary)
        check("damping diameter", 0 <= exact-truncated <= 2*h**40/(1-h))


def damping_states():
    ell, h = F(1, 4), F(1, 2)
    t, s = F(3, 10), F(9, 20)
    for age in range(20, 101):
        end = 9*age//8+1
        check("age cover", 2*t**age/(1-h) <= s**end)
    for alphabet in ((0, 1), (-1, 1)):
        # Lower oriented extreme is optimal for binary, also extremal for bipolar.
        def extremal(j):
            return max(alphabet) if j%2 else min(alphabet)
        def G(r):
            return (max(alphabet)*r-min(alphabet)*r*r)/(1-r*r)
        D = G(h)-G(ell)
        M = (G(h)+G(ell))/2
        delta = F(1, 2**140)
        intervals = []
        for age in (3, 9, 27):
            word = [extremal(j) for j in range(180)]
            word[0] = max(alphabet)
            word[age] = min(alphabet)+max(alphabet)-word[age]
            lo, hi = [-dot(kernel(r, -1, len(word)), word)+word[0] for r in (ell,h)]
            pair = (hi-D/2-delta, lo+D/2+delta)
            a = max(alphabet)-min(alphabet)
            trunc = 2*h**len(word)/(1-h)
            check("packing", M-a*h**age-delta-trunc <= pair[0] <= pair[1]
                  <= M-a*ell**age+delta+trunc)
            intervals.append(pair)
        check("packing", all(u[1]<v[0] for u,v in zip(intervals, intervals[1:])))
        # At pi/2 choose r=1/2 or 1/4, so decimated h'=1/4,l'=1/16.
        # Common present and one common continuation distinguish all nine pairs.
        rates = (F(1, 4), F(1, 2))
        D2 = G(rates[1]**2)-G(rates[0]**2)
        packs = []
        for p in (2, 6, 18):
            u = [extremal(j) for j in range(90)]
            u[p] = min(alphabet)+max(alphabet)-u[p]
            packs.append(u)
        families = []
        for first, second in product(packs, repeat=2):
            word = [bit for pair in zip(first, second[1:]) for bit in pair] + [first[-1]]
            times = []
            for stream, oracle in ((word, first), ([second[0]]+word, second)):
                vals = [-dot(kernel(r, 0, len(stream)), stream) for r in rates]
                check("quarter turn", vals == [-dot(kernel(r*r,-1,len(oracle)),oracle)
                                               for r in rates])
                times.append((max(vals)-D2/2-delta,min(vals)+D2/2+delta))
            families.append(times)
        for pair1, pair2 in combinations(families, 2):
            check("quarter turn", any(a[1]<b[0] or b[1]<a[0] for a,b in zip(pair1,pair2)))


def capped(word, cap):
    seen = [set(), set()]
    for j, bit in enumerate(word[:cap]):
        seen[j%2].add(bit)
        if min(map(len, seen)) == 2:
            return word[:j+1]
    return word[:cap]


def uncertain_frequency():
    r = F(1, 10)
    C = r/(1-r*r)
    check("frequency domination", r*(1+r)/(1-r)**3-r < r)
    check("frequency domination", 2*r*r/(1-r)+r**4/(1-r)<C)
    cap = 6
    slack = r**cap/(1-r)
    for alphabet in ((0, 1), (-1, 1)):
        # Check the actual update through startup, witness, cap and parity changes.
        length = 9
        coeff = [kernel(r, F(i, 4), length) for i in range(-4, 5)]
        for word in product(alphabet, repeat=length):
            state = ()
            for k, symbol in enumerate(reversed(word), 1):
                state = capped((symbol,)+state, cap)
                check("suffix update", state == capped(word[-k:], cap))
            estimate = sum(r**j*state[j] for j in range(0, len(state), 2))
            vals = [dot(row, word) for row in coeff]
            if abs(word[1]) == 1:
                check("frequency domination", vals == sorted(vals, reverse=word[1]<0))
            check("frequency decoder", max(abs(v-estimate) for v in vals) <= C+slack)
            check("frequency diameter", max(vals)-min(vals) <= 2*C)
        for n in range(1, 8):
            centers = sorted(sum(r**(2*i)*v for i, v in enumerate(bits))
                             for bits in product(alphabet, repeat=n))
            sep = (max(alphabet)-min(alphabet))*r**(2*n-2)*(1-2*r*r)/(1-r*r)
            check("common digits", len(set(centers))==2**n)
            check("common digits", min(b-a for a,b in zip(centers,centers[1:]))>=sep)
            delta = sep/5
            tail = C-sum(r**j for j in range(1, 2*n+5, 2))
            check("common digits", tail+delta < sep/2)
        for H in range(1, 12):
            states = {capped(u, H) for n in range(H+1) for u in product(alphabet,repeat=n)}
            check("state count", 2**(H//2) <= len(states) <= 40*2**((H+1)//2))
    # Fully extremal odd digits attain the continuous-parameter bound in the limit.
    high = kernel(r, 1, 40)
    low = kernel(r, -1, 40)
    check("frequency diameter", 2*C - sum(sub(high, low)) == 2*C*r**40)


def resonant_suffix(word, m, extra, cap):
    seen = [set() for _ in range(m)]
    for j, value in enumerate(word[:cap]):
        for b in range(m):
            if j % m != b:
                seen[b].add(value)
        if all(len(bits) == 2 for bits in seen):
            return word[:min(cap, j+1+extra)]
    return word[:cap]


def resonant_intervals():
    r = F(1, 10)
    cap = 6
    n = 9
    slack = r**cap/(1-r)
    for m, x in ((3, F(-1, 2)), (4, F(0)), (6, F(1, 2))):
        a = [1-cheb(j,x) for j in range(m)]
        check("resonant period", a[0] == 0 and min(a[1:]) > 0)
        check("resonant period", all(cheb(j,x) == cheb(j+m,x) for j in range(2*m)))
        D = sum(v*r**j for j,v in enumerate(a))/(1-r**m)
        slow = kernel(r, 1, n)
        fast = kernel(r, x, n)
        check("resonant diameter", 0 <= D-sum(sub(slow,fast)) <= 2*r**n/(1-r))
        # One extra lag suffices for these constants. Check both margins.
        deriv_tail = r*(1+r)/(1-r)**3-r
        check("resonant payment", 2*r**2/(1-r) < min(a[1:]))
        check("resonant payment", 2*r**2/(1-r) < D-(1-x)*deriv_tail)
        grids = [kernel(r,x+(1-x)*i/4,n) for i in range(5)]
        for alphabet in ((0,1),(-1,1)):
            fibers = defaultdict(list)
            for word in product(alphabet, repeat=n):
                state = resonant_suffix(word,m,1,cap)
                prior = resonant_suffix(word[1:],m,1,cap)
                check("resonant update", state == resonant_suffix((word[0],)+prior,m,1,cap))
                vals = [dot(row,word) for row in grids]
                fibers[state].extend((min(vals),max(vals)))
            for vals in fibers.values():
                check("resonant fibers", max(vals)-min(vals)<=D+2*slack)
            for digits in range(1, 7):
                centers = sorted(sum(r**(m*i)*v for i,v in enumerate(word))
                                 for word in product(alphabet, repeat=digits))
                sep = (alphabet[1]-alphabet[0])*r**(m*(digits-1))*(1-2*r**m)/(1-r**m)
                check("resonant packing", min(b-a for a,b in zip(centers,centers[1:]))>=sep)


def inference():
    # Projection of page keys, renormalized omitted mass, and directional values.
    keys = [(1, -2), (2, 1), (-1, -1), (1, 2)]
    values = [2, -1, 1, -2]
    for query in product((-1, 1), repeat=2):
        scores = [dot(query, key) for key in keys]
        bounds = [(min(v), max(v)) for v in zip(*keys[2:])]
        upper_score = sum(max(q*a, q*b) for q, (a,b) in zip(query, bounds))
        check("page bounds", max(scores[2:])<=upper_score)
        weights = list(map(exp, scores))
        Z, tail = sum(weights[:2]), sum(weights[2:])
        U = 2*exp(upper_score)
        tau = tail/(Z+tail)
        mu = dot(weights[:2], values[:2])/Z
        other = dot(weights[2:], values[2:])/tail
        full = dot(weights, values)/(Z+tail)
        check("page bounds", tau <= U/(Z+U)+1e-15)
        check("page bounds", abs(full-mu-tau*(other-mu))<=1e-14)
        check("page bounds", abs(full-mu)<=U/(Z+U)*max(abs(v-mu) for v in values[2:])+1e-14)
    # Different expert norms and mixed-bit error.
    weights = (F(1,2), F(1,3), F(1,6))
    for expert in product((-1,1), (-2,2), (-4,4)):
        for diff in (-F(1,8), F(1,8)):
            full = dot(weights, expert)
            approx = weights[0]*expert[0]+weights[1]*(expert[1]+diff)
            bound = weights[1]*abs(diff)+weights[2]*4
            check("expert bounds", abs(full-approx)<=bound)


if __name__ == "__main__":
    signed_adjoint()
    delayed_paths()
    reach_and_switches()
    temporal_support()
    damping_states()
    uncertain_frequency()
    resonant_intervals()
    inference()
    for group, count in checks.items():
        print(f"{group:22} {count:5d} passed")
    print(f"PASS: {sum(checks.values())} checks in {len(checks)} groups")
