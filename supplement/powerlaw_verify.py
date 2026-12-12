"""Exact finite certificates for the power-law filter. Python 3.12, standard library."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import ceil, isqrt, prod
from random import Random


def check(condition, message="verification check failed"):
    if not condition:
        raise RuntimeError(message)


def terminal_book(b, precision):
    """Descending correction levels. Adjacent levels cover every deficit between them."""
    a = 2
    theta = (a + 1) / (b + 1)
    # gain = (2/b)*2^(b-2) >= 9/8. Raising to the denominator is exact.
    check(((F(9, 8)*b/2) ** b.denominator
            <= 2 ** ((b-2)*b.denominator).numerator), "linear gain check failed")
    # c = min(1,1/(4*b^theta)) >= 1/16 since theta <= 1 and b <= 4.
    check(0 < theta < 1 and 1 <= b <= 4, "parameter range failed")
    levels = [F(1, 4)]  # Bounds every E_b, including the padding.
    threshold = F(1, 2**64)
    while levels[-1] > threshold:
        old = levels[-1]
        new = max(threshold, F(8, 9)*old)
        check(new < old <= F(9, 8)*new, "coarse level step failed")
        levels.append(new)
    k = 64
    while k < precision:
        # If 2^-j <= E_b <= 2^-k, E_a >= (2^-j)^theta / 16 >= 2^-k.
        j = min(precision, (k-4)//theta)
        check(k < j and j*theta + 4 <= k, "fine level step failed")
        k = j
        levels.append(F(1, 2**k))
    check(levels[-1] == F(1, 2**precision), "final precision level mismatch")
    # The last boundary E_b=δ and everything below it uses correction zero.
    levels[-1] = F(0)
    return tuple(levels)


def offline_online_separation(b, precision):
    levels = terminal_book(b, precision)
    K = 2*len(levels)
    delta = F(1, 2**precision)
    # C_b >= 1/64 and S<=2*n^-3 per slow tap. n/2 fast, <2K slow.
    check((2*F(1, 64)/b)**b.denominator * 3**int((b+1)*b.denominator) <= 1, "fast band constant failed")
    if b == F(5, 2):
        e = 64
        n = 2**e
        check(e*b == int(e*b), "non-integral exponent scaling")
        fast = F(1, 64*2**int(e*b))
        check(fast-delta > F(4*K, n**3)+2*delta, "narrow-spread forced band failed")
        minimum = ceil((fast-3*delta)*n**3/4)
    else:
        # K+1 disjoint compulsory bands, all at the same T.
        check(b == 3, f"expected b=3 for unit-spread separation, got {b}")
        step = 1
        while 2**(3*step) <= 512*K:
            step += 1
        e = step*K
        n = 2**e
        # δ <= n_last^-3/512 implies 3δ < n_i^-3/128 at every scale.
        check(3*delta*n**3 < F(1, 128), "unit-spread slack too large for disjoint bands")
        check(F(4*K, 2**(3*step))+F(1, 128) < F(1, 64), "unit-spread adjacent band separation failed")
        minimum = K+1
    print(f"[2,{b}]  delta=2^-{precision}  T=2^{e+1}  "
          f"offline labels={K}  online states>={minimum}")
    return levels


Q = 96
UNIT = 1 << Q


@cache
def fast_tail(j):
    """Integer outward bounds, in units of 2^-96, for (j+1)^(-5/2)."""
    den = (j+1)**5
    k = isqrt((UNIT*UNIT)//den)
    check(k*k*den <= UNIT*UNIT < (k+1)**2*den, f"fast_tail enclosure failed at j={j}")
    return k, k + (k*k*den != UNIT*UNIT)


@cache
def slow_tail(j):
    return F(1, (j+1)**2)


def slow_tap(j):
    return slow_tail(j)-slow_tail(j+1)


def fast_tap_upper(j):
    return F(fast_tail(j)[1]-fast_tail(j+1)[0], UNIT)


def mesh(H):
    rows = []
    p, w = 0, 1
    while p < H:
        def bounds(width):
            # The bins describe ages d in the older list. Physical age is 1+d.
            last = p if width == 1 else p+2*width-1
            # All taps decrease with age by convexity of x^(-b).
            return fast_tap_upper(1+p), slow_tap(1+last)
        while 2*w <= H:
            f, s = bounds(2*w)
            if 4*f > s:
                break
            w *= 2
        f, s = bounds(w)
        check(0 < f <= s, f"invalid row tap bounds at p={p}, w={w}")
        rows.append((p, w, f, s))
        p += w
    # The admissible loss factor can only rise as a bin is transported.
    factors = [s//f for _, _, f, s in rows]
    for i in range(len(rows)-2, -1, -1):
        factors[i] = min(factors[i], factors[i+1])
    caps = [(2*w+r-1)//r for (_, w, _, _), r in zip(rows, factors)]
    check(all(c*r >= 2*w for c, r, (_, w, _, _) in zip(caps, factors, rows)), "cap factor check failed")
    return rows, factors, caps


def enter(rows, row, t):
    if row < len(rows):
        p, w, *_ = rows[row]
        return row, t % w == p % w
    return None


def advance(rows, label, t):
    i, sealed = label
    p, w, *_ = rows[i]
    if t % w != p % w:
        return label
    return enter(rows, i+1, t) if sealed else (i, True)


def transport(rows, hist, t, previous, caps=None):
    dest = Counter()
    for (label, bit), count in hist.items():
        target = advance(rows, label, t)
        if target is not None:
            dest[target, bit] += count
    dest[enter(rows, 0, t), previous] += 1
    if caps is not None:
        for (label, bit), count in dest.items():
            dest[label, bit] = min(count, caps[label[0]])
    return dest


def histogram_checks():
    H = 256
    rows, factors, caps = mesh(H)
    period = 2**H.bit_length()
    maxage = max(p+2*w for p, w, _, _ in rows)
    widths = [2*w for _, w, _, _ in rows]
    last_p, last_w, _, _ = rows[-1]
    last_tail = F(fast_tail(last_p+1)[1], UNIT)
    last_cap = ceil(last_tail/slow_tap(last_p+2*last_w))
    check(0 < last_cap < 2*last_w and last_tail <= last_cap*slow_tap(last_p+2*last_w), "invalid last_cap")
    endcaps = [*widths[:-1], last_cap]
    exact, clipped, terminal = Counter(), Counter(), Counter()
    # Start at physical phase zero with the true infinite all-zero padding.
    for t in range(-maxage, 1):
        exact = transport(rows, exact, t % period, False)
        clipped = transport(rows, clipped, t % period, False, caps)
        terminal = transport(rows, terminal, t % period, False, endcaps)
    rng = Random(270127)
    length = 600
    streams = [
        [False]*length, [True]*length,
        [i % 2 == 0 for i in range(length)],
        [i in (0, 1, 19, 150, 512) for i in range(length)],
        [(i//63) % 2 == 1 for i in range(length)],
        [bool(rng.getrandbits(1)) for _ in range(length)],
    ]
    checks = losses = saturation = 0
    slack = F(2*fast_tail(H+1)[1], UNIT)
    for stream in streams:
        full, cap, end = exact.copy(), clipped.copy(), terminal.copy()
        seen, last = [], False
        for t, bit in enumerate(stream, 1):
            full = transport(rows, full, t % period, last)
            cap = transport(rows, cap, t % period, last, caps)
            end = transport(rows, end, t % period, last, endcaps)
            check(all(end[key] == min(count, endcaps[key[0][0]]) for key, count in full.items()), "endcap invariant failed")
            check(all(cap[key] <= count <= factors[key[0][0]]*cap[key]
                       for key, count in full.items()), "clipped transport invariant failed")
            losses += int(full != cap)
            fast = sum(fast_tap_upper(j) for j, h in enumerate(reversed(seen), 1) if h == bit)
            slow = sum((slow_tap(j) for j, h in enumerate(reversed(seen), 1) if h == bit), F())
            if not bit:
                fast += F(fast_tail(t)[1], UNIT)
                slow += slow_tail(t)
            for hist, lossy in [(full, False), (cap, True)]:
                v = sum((rows[i][2]*count*(factors[i] if lossy else 1)
                         for ((i, _), h), count in hist.items() if h == bit), F())
                check(fast <= v+slack and v <= slow, "histogram readout out of enclosure")
                checks += 1
            paid = any(i == len(rows)-1 and h == bit and count == last_cap
                       for ((i, _), h), count in end.items())
            v_end = sum((rows[i][2]*count for ((i, _), h), count in end.items()
                         if h == bit and (i < len(rows)-1 or not paid)), F())
            if paid:
                v_end += last_tail
            check(fast <= v_end+slack and v_end <= slow, "terminal cap readout out of enclosure")
            saturation += paid
            checks += 1
            seen.append(bit)
            last = bit
    check(losses > 0 and any(c < 2*w for c, (_, w, _, _) in zip(caps, rows)), "expected non-trivial clipping")
    check(saturation > 0, "expected terminal saturation to trigger")
    def bits(bounds):
        return (2*prod((c+1)**4 for c in bounds)-1).bit_length()
    def field_bits(bounds):
        return 1 + sum(4*c.bit_length() for c in bounds)
    print(f"[2,5/2]  transported histogram rows={len(rows)}  readouts={checks}  "
          f"ticks with clipped counts={losses}  terminal payments={saturation}  violations=0")
    print(f"[2,5/2]  packed private bits: exact={bits(widths)}  "
          f"ratio caps={bits(caps)}  terminal cap={bits(endcaps)}  "
          f"last threshold={last_cap}/{2*last_w}")
    print(f"[2,5/2]  per-counter fixed-width bits (incl. newest bit): exact={field_bits(widths)}  "
          f"ratio caps={field_bits(caps)}  terminal cap={field_bits(endcaps)}")


def unit_spread_match_limits(precision):
    """Invert the proved fixed-match obstruction by exact integer comparisons."""
    minima = []
    for J in (1, 4, 16):
        ratio = 3*(8*J+1)  # a=2
        def possible(K):
            return 4*(ratio**K+2)**3 >= 2**precision
        lo, hi = 0, 1
        while not possible(hi):
            hi *= 2
        while hi-lo > 1:
            mid = (hi+lo)//2
            if possible(mid):
                hi = mid
            else:
                lo = mid
        check(not possible(hi-1) and possible(hi), f"binary search boundary failed for J={J}")
        minima.append(f"J={J}: {hi}")
    print(f"[2,3]  delta=2^-{precision}  first-J-match label lower bounds: " + ", ".join(minima))


def terminal_cap_scaling():
    """Last-row payment on the actual Lean r=9/8 mesh at four dyadic horizons."""
    r = F(9, 8)
    gs = []
    for k in (4, 8, 16, 32):
        H = 2**(9*k)
        h = H.bit_length()  # H.log2 + 1
        P = 1 << h          # 2 * H
        G = 0
        rp = F(1)
        while rp < h:
            G += 1
            rp *= r
        gs.append(G)
        p0 = 0
        rp = F(1)
        for _ in range(G):
            exp = (rp.numerator + rp.denominator - 1) // rp.denominator
            p0 += 1 << min(h, exp)
            rp *= r
        check(p0 < H, f"expected retained candidate last row at k={k}")
        # Uniform over any initial unit-row shift N >= 0 with p = N + p0 < H:
        # S_{5/2}(p+1)^2 = (p+2)^(-5) <= (p0+2)^(-5), and p + 2*P < 5*H.
        cap_bound = 16 * 2**(7*k)  # 16 * H^(7/9)
        check(cap_bound < 2 * P, f"cap_bound exceeded 2*P at k={k}")
        check(F(1, (p0 + 2)**5) <= (cap_bound * slow_tap(5*H))**2,
              f"actual mesh cap bound failed at k={k}")
    print(f"[2,5/2]  actual Lean mesh (r=9/8, P=2H) terminal cap <= 16 H^(7/9) at H=2^36, 2^72, 2^144, 2^288 (G={gs})")


def short_words(b, levels, precision):
    """Independent direct convolution check, including both reflected orientations."""
    delta = F(1, 2**precision)
    ascending = levels[::-1]
    checked = 0
    for n in range(1, 9):
        for w in product((False, True), repeat=n):
            match = [j for j in range(1, n) if w[-1-j] == w[-1]]
            slow = sum((slow_tap(j) for j in match), F())
            if b == 3:
                fast_hi = sum((F(1, (j+1)**3)-F(1, (j+2)**3) for j in match), F())
                pad = F(1, (n+1)**3)
            else:
                fast_hi = sum((fast_tap_upper(j) for j in match), F())
                pad = F(fast_tail(n)[1], UNIT)
            if not w[-1]:
                slow += slow_tail(n)
                fast_hi += pad
            # A single correction works for the full interval of possible fast values.
            v = ascending[bisect_left(ascending, fast_hi-delta)]
            check(fast_hi-delta <= v <= slow+delta, f"short_words check failed at b={b}, n={n}")
            checked += 1
    return checked


if __name__ == "__main__":
    sub = offline_online_separation(F(5, 2), 180)
    unit = offline_online_separation(F(3), 100000)
    n = short_words(F(5, 2), sub, 180) + short_words(F(3), unit, 100000)
    print(f"direct terminal word checks through length 8: {n}")
    histogram_checks()
    terminal_cap_scaling()
    unit_spread_match_limits(100000)
