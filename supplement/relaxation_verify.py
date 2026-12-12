"""Finite exact checks for DESIGN-NOTES.md. Run with Python 3.12."""
from fractions import Fraction as F
from itertools import product
from random import Random


def check(condition, message="verification check failed"):
    if not condition:
        raise RuntimeError(message)


def rows(period, cutoff, slack):
    points, widths = [0], []
    while points[-1] < cutoff:
        limit = min(period, (slack(points[-1]) + 1) // 2)
        width = 1 << (limit.bit_length() - 1)
        widths.append(width)
        points.append(points[-1] + width)
    return points, widths


def ceiling(t, width, period):
    block, phase = divmod(t, period)
    return block * period + min(period, ((phase + width - 1) // width) * width)


def encode(i, end, t, points, period):
    # Relative endpoint, compressed to its index among mesh points.
    p, w = points[0][i], points[1][i]
    first = ceiling(t - p - w + 1, w, period)
    rank = 0
    while first < end:
        first = ceiling(first + 1, w, period)
        rank += 1
    check(first == end and rank < 6, f"unexpected rank/endpoint in encode: {first} vs {end}, rank={rank}")
    return i, rank


def tick(label, clock, mesh, period, reset=False):
    p, w = mesh
    if reset:
        return encode(0, ceiling(clock, w[0], period), clock, mesh, period)
    if label is None:
        return None
    i, rank = label
    end = ceiling(clock - 1 - p[i] - w[i] + 1, w[i], period)
    for _ in range(rank):
        end = ceiling(end + 1, w[i], period)
    if clock == p[i + 1] + end:
        i += 1
        if i == len(w):
            return None
        end = ceiling(end, w[i], period)
    return encode(i, end, clock, mesh, period)


def ladder_checks():
    checks = 0
    for period in [1, 2, 3, 5, 8, 13, 31, 32, 65]:
        for slack in [lambda x: 1, lambda x: x + 1, lambda x: (x + 1)**2,
                      lambda x: 1 if x < 37 else 130]:
            mesh = rows(period, 100, slack)
            p, w = mesh
            for birth in range(period):
                state = tick(None, birth, mesh, period, True)
                for age in range(p[-1] + period + 1):
                    if state is None:
                        check(age >= 100, f"expired early at age={age}")
                    else:
                        i, _ = state
                        check(
                            p[i] <= age <= p[i] + 2*w[i]-1 <= p[i]+slack(p[i]),
                            f"age bound failed at age={age}, row={i}",
                        )
                        end = ceiling(birth, w[i], period)
                        check(state == encode(i, end, birth + age, mesh, period), "state encoding mismatch")
                    checks += 1
                    state = tick(state, (birth + age + 1) % period, mesh, period)
    print("periodic age certificates checked:", checks)


def rc_checks():
    for lo, hi in [(F(3, 5), F(9, 10)), (F(2, 5), F(3, 5))]:
        # Tail bound after the finite search.
        peak = max(hi**k - lo**k for k in range(1, 65))
        check(hi**65 < peak, f"tail bound did not drop below peak on [{lo}, {hi}]")
        ks = [k for k in range(1, 65) if hi**k-lo**k == peak]
        grid = [lo, (2*lo+hi)/3, (lo+hi)/2, (lo+2*hi)/3, hi]
        states = [tuple(F(0) for _ in grid)]
        for _ in range(9):
            states = [tuple(a*x+(1-a)*u for a, x in zip(grid, st))
                      for st in states for u in [0, 1]]
            check(all(max(st)-min(st) <= peak for st in states), "RC state diameter exceeded peak")
        print("RC interval, peak exponents, floor:", lo, hi, ks, peak/2)
        for m in range(10):
            best = F(0)
            for suffix in product([0, 1], repeat=m):
                ranges = []
                for z in grid:
                    x = sum((1-z)*z**j*u for j,u in enumerate(suffix))
                    ranges.append((x, x+z**m))
                best = max(best, max(y for _,y in ranges)-min(x for x,_ in ranges))
            check(best == (hi**m if m <= ks[0] else peak+lo**m), f"sliding-window overlap mismatch at m={m}")
        print("exact sliding-window overlap verified for window lengths 0 through 9")
    tap = lambda a: (1-a)*a**2
    values = [tap(a) for a in [F(3,5), F(2,3), F(9,10)]]
    check(values[1] > max(values[0], values[2]), "expected interior peak on history 100")
    print("100 history at three retentions:", *values)


def resource_checks():
    # l=1/4, h=1/2, 2*delta = 4^-M. Here M is the exact raw window length
    # (whereas RCFull.M uses ceil(-ln delta)).
    M = 2**32
    print("M =", M, "period, rows, private states upper, private states lower")
    for P in [2**18, 2**22, 2**24, 2**26, 2**32]:
        # Stop materializing once the maximal step is reached.
        p, count = 0, 0
        while p < M:
            w = 1 << (min(P, max(1, (p+1)//2)).bit_length()-1)
            if w == P:
                count += (M-p+P-1)//P
                break
            count += 1
            p += w
        # Two slot labels per row + old; two latest adjacent bits.
        private = 4*(2*count+1)
        # For p>=1, h^(2p+2)<=l^p/4. Use only p<=M-1.
        p, chain = 1, 0
        while p <= M-1:
            p, chain = 2*p+2, chain+1
        print(P, count, private, max((M+P-1)//P, chain))
        if P == 2**24:
            k = P*private**2
            check(k < M**2, "packed joint count must beat separate-register square")
            print("two filters: packed joint upper states/bits", k, (k-1).bit_length(),
                  "separate-register lower states/bits", M**2, (M**2-1).bit_length(),
                  "sliding-window bits", 2*M)


def marked_checks():
    lo, hi = F(1, 4), F(1, 2)
    delta = F(1, 4**512)
    check(lo**385 > 2*delta, "early pumping bound failed")
    midpoint = (lo+hi)/2
    previous = None
    marks = []
    for scale in [2, 20, 96]:
        # Warm both endpoint devices through one full zero block.
        low_x = high_x = F(0)
        corrections = []
        for t in range(1, 385):
            position = (t-1) % (2*scale) + 1
            bit = int(position > scale)
            low_x = lo*low_x+(1-lo)*bit
            high_x = hi*high_x+(1-hi)*bit
            if position >= scale+(scale+1)//2:
                # Observed state is before the common zero probe.
                corrections.append((midpoint-(lo*low_x+(hi-lo)/2+delta),
                                    midpoint-(hi*high_x-(hi-lo)/2-delta)))
        # Necessary correction interval for each mark; take their enclosing interval.
        band = min(x for x,_ in corrections), max(y for _,y in corrections)
        check(all(x <= y for x,y in corrections), "empty correction interval")
        if previous is not None:
            check(band[1] < previous[0], "probe bands failed to separate")
        previous = band
        marks.append(len(corrections))
    print("disjoint second-coordinate probe bands; marks per 384 ticks:", *marks)


def power_checks():
    for j in [16, 256, 65536]:
        slow = F(1,(j+1)**2)-F(1,(j+2)**2)
        # Square to compare with half-integer powers using rationals only.
        squared = [slow**2*(j+1)**twice_beta for twice_beta in [5,6,8]]
        check(squared[0] < 1 < squared[1] < squared[2], f"unexpected ratio ordering at j={j}")
        print("age, squared payment/tail ratios [2.5,3,4], integer floors:",
              j, *[int(x) for x in squared])
    check((F(1,4)-F(1,16))/2 == F(3,32), "power diameter mismatch")
    for M in [16,256,65536]:
        # delta = 1/(2*(M+1)^4), so exactly M raw bits.
        twice_delta = F(1,(M+1)**4)
        check(F(1,(M+1)**4) <= twice_delta < F(1,M**4), f"raw threshold mismatch at M={M}")
        p, chain = 2, 1
        while F(1,p**4) >= 2*twice_delta:
            q = 2*p*p
            check(F(1,p**4)-F(1,q**2) > twice_delta, f"clock chain gap failed at p={p}")
            chain += 1
            p = q
        age, stages = 1, 1  # age zero has its own singleton
        while age < M:
            width = 1
            while 2*(age+1)**4 >= (age+4*width+1)**3:
                width *= 2
            end = age+2*width-1
            if 2*(age+1)**4 < (end+2)**3:
                # The fixed recent-age fallback handles the early rows.
                check(age <= 3 and width == 1, f"fallback age too large: age={age}, width={width}")
            else:
                check(F(1,(age+1)**4) <= F(2,(end+2)**3), f"power payment bound failed at age={age}")
            age += width
            stages += 1
        print("power [2,4]: sliding-window bits, autonomous lower states, clock chain, rows:",
              M, M, chain, stages)


def counting_checks():
    rng = Random(529)
    for K, n in product(range(1, 9), [32, 57, 91]):
        for _ in range(20):
            spans = {0: (0, 0)}
            for _ in range(n):
                dest = {}
                for low, high in spans.values():
                    for bit in range(2):
                        nxt = rng.randrange(K)
                        a, b = dest.get(nxt, (n+1, -1))
                        dest[nxt] = min(a, low+bit), max(b, high+bit)
                spans = dest
            check(any(a < 2*K and 2*b >= n for a,b in spans.values()), f"sparse/dense collision failed at K={K}, n={n}")
    print("480 layered counting programs passed the sparse/dense collision test")

    # At b=5/2, 1/64 is below b/(2*3^(b+1)), as checked by squaring.
    check(F(1,64)**2 < F(25,16*3**7), "fast constant bound failed at b=5/2")
    n, K = 2**24, 8
    fast_scale = F(1, 2**60)  # n^(-5/2)
    delta = fast_scale/2048
    check(fast_scale/64-delta > F(4*K,n**3)+2*delta, "narrow-spread forced band failed")
    print("narrow-spread [2,5/2] verified width >", K, "at delta", delta)

    K = 4
    scales = [16**i for i in range(1, K+2)]
    delta = F(1,1024*scales[-1]**3)
    bands = [(F(1,64*n**3)-delta, F(4*K,n**3)+2*delta) for n in scales]
    check(F(1,64) <= F(3,2*3**4), "fast constant bound failed at b=3")
    check(all(x <= y for x,y in bands), "empty unit-spread band")
    check(all(bands[i+1][1] < bands[i][0] for i in range(K)), "unit-spread bands overlapped")
    print("unit-spread [2,3] disjoint forced bands:", len(scales), "at delta", delta)


if __name__ == "__main__":
    ladder_checks()
    rc_checks()
    resource_checks()
    marked_checks()
    power_checks()
    counting_checks()
