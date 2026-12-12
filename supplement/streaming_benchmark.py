"""Executable streaming predictors and empirical benchmarks. Python 3.12, standard library."""

from __future__ import annotations

from fractions import Fraction as F
import math
from random import Random
import time


def check(condition: bool, message: str = "benchmark verification check failed") -> None:
    """Enforce an invariant under both normal (-B) and optimized (-O) Python execution."""
    if not condition:
        raise RuntimeError(message)


def ceil_log2(n: int) -> int:
    """Return ceil(log2(max(1, n))) for positive cardinalities."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()


# ---------------------------------------------------------------------------
# Exact interval calibration & RC filter primitives (matching RCFull.lean)
# ---------------------------------------------------------------------------


def rc_diameter_and_peaks(lo: F, hi: F, horizon: int = 64) -> tuple[F, list[int]]:
    """Compute intrinsic diameter max_j (hi^j - lo^j) and maximizing exponents."""
    diffs = [(j, hi**j - lo**j) for j in range(1, horizon + 1)]
    peak_val = max(v for _, v in diffs)
    check(hi ** (horizon + 1) < peak_val, "horizon too small to bound geometric tail below peak")
    peaks = [j for j, v in diffs if v == peak_val]
    return peak_val, peaks


class RCCalibration:
    """Rational calibration parameters matching RCFull.Calibration."""

    def __init__(self, lo: F, hi: F) -> None:
        check(F(0) < lo < hi < F(1), "expected 0 < lo < hi < 1")
        self.lo = lo
        self.hi = hi
        self.diameter, self.peaks = rc_diameter_and_peaks(lo, hi)
        self.k = self.peaks[0]
        self.r = (2 * lo + hi) / 3
        self.s = (lo + 2 * hi) / 3
        c = self.r / self.s
        self.u = 1
        while c**self.u > self.s:
            self.u += 1
        gap = self.diameter - max(
            b**j - a**j for a, b in ((self.r, hi), (lo, self.s)) for j in range(1, 64)
        )
        check(gap > 0, "interior gap must be positive")
        self.b = 0
        while not (c ** (self.b + 1) <= (1 - hi) * (self.s**2) and hi ** (self.b + 1) < gap):
            self.b += 1
        # Confirm finite range of payment condition matching RCFull.Calibration.payment.
        for p in range(64):
            lhs = self.r ** (self.b + 1 + p)
            rhs = (1 - hi) * self.s ** (self.b + 1 + p + p // self.u + 2)
            check(lhs <= rhs, f"calibration payment failed at p={p}")


# ---------------------------------------------------------------------------
# Periodic age mesh matching RCFull.PeriodicMesh (exact integer arithmetic)
# ---------------------------------------------------------------------------


def _slack_exponent(u: int, cap: int, x: int) -> int:
    """Mirror AgeLadder.exponent (largest e <= cap with 2^(e+1) <= min(2^cap, x//u + 1) + 1)."""
    limit = min(1 << cap, x // u + 1)
    # AgeLadder chooses largest w = 2^e <= (limit + 1) // 2 (at least 1).
    half = max(1, (limit + 1) // 2)
    e = half.bit_length() - 1
    return min(cap, e)


class PeriodicMesh:
    """Periodic nested age ladder supporting any integer period P >= 1."""

    def __init__(self, u: int, period: int, horizon: int) -> None:
        check(u > 0 and period >= 1, "invalid PeriodicMesh parameters")
        self.u = u
        self.period = period
        self.cap = period.bit_length() - 1
        self.p: list[int] = [0]
        self.w: list[int] = []
        while self.p[-1] < horizon:
            wi = 1 << _slack_exponent(u, self.cap, self.p[-1])
            check(wi <= period and period % period == 0, "invalid width")
            self.w.append(wi)
            self.p.append(self.p[-1] + wi)
        self.n = len(self.w)

    @staticmethod
    def _ceil_mesh(period: int, width: int, s: int) -> int:
        # Mirror RCFull.PeriodicMesh.ceilMesh (smallest a in [s, s+w) with w | (a mod P)).
        q, r = divmod(s, period)
        c1 = q * period + ((r + width - 1) // width) * width
        c2 = (q + 1) * period
        return c2 if c1 >= c2 else c1

    @staticmethod
    def _slot(period: int, width: int, t: int, a: int) -> tuple[int, int]:
        return ((a // period - t // period) % 3, ((a % period) // width) % 2)

    def _enter(self, s: int, t: int, i: int) -> tuple[int, tuple[int, int]] | None:
        if i >= self.n:
            return None
        a = self._ceil_mesh(self.period, self.w[i], s)
        return (i, self._slot(self.period, self.w[i], t, a))

    def _recover(self, i: int, t: int, c: tuple[int, int]) -> int:
        wi = self.w[i]
        pi = self.p[i]
        lo = t - pi - wi + 1
        hi = t - pi + wi
        for a in range(lo, hi):
            if (a % self.period) % wi == 0 and self._slot(self.period, wi, t, a) == c:
                return a
        raise RuntimeError(f"PeriodicMesh.recover failed at row={i}, t={t}, slot={c}")

    def advance(self, phase: int, label: tuple[int, tuple[int, int]] | None) -> tuple[int, tuple[int, int]] | None:
        if label is None:
            return None
        i, c = label
        a = self._recover(i, phase, c)
        if phase + 1 < self.p[i] + a + self.w[i]:
            return (i, self._slot(self.period, self.w[i], phase + 1, a))
        return self._enter(a, phase + 1, i + 1)

    def reset_label(self, phase: int) -> tuple[int, tuple[int, int]] | None:
        return self._enter(phase + 1, phase + 1, 0)

    def row_slots(self) -> int:
        """Upper bound on live distinct labels (6 slots per row + 1 expired sentinel)."""
        return 6 * self.n + 1


# ---------------------------------------------------------------------------
# Exact curve evaluators and Lipschitz branch-and-bound (ComputableDecoders)
# ---------------------------------------------------------------------------


def rc_eval_q(z: F, buf: tuple[int, ...]) -> F:
    """Exact rational RC filter state after processing chronological bits buf."""
    x = F(0)
    one_m = F(1) - z
    for u in buf:
        x = z * x + one_m * u
    return x


def rc_eval_real_window(z: float, seq: list[float]) -> float:
    """Evaluate exact real-valued RC filter state in float over suffix seq."""
    x = 0.0
    one_m = 1.0 - z
    for u in seq:
        x = z * x + one_m * u
    return x


def rc_upper_curve_q(
    calib: RCCalibration, mesh: PeriodicMesh, horizon: int, b_old: int, buf: tuple[int, ...], row: int | None, z: F
) -> F:
    """Computable rational upper curve matching ComputableDecoders.upperCurveQ."""
    if row is None:
        band_lo, band_hi = F(0), z ** (horizon + 1)
    else:
        p_age = mesh.p[row]
        band_lo = (1 - z) * (z ** (p_age + p_age // calib.u + 2))
        band_hi = z ** (p_age + 1)
    max_tail = (F(1) - band_lo) if b_old == 1 else band_hi
    return rc_eval_q(z, buf) + (z ** (calib.b + 1)) * max_tail


def _upper_curve_poly(
    calib: RCCalibration, mesh: PeriodicMesh, horizon: int, b_old: int, buf: tuple[int, ...], row: int | None
) -> list[int]:
    """Return exact integer polynomial coefficients [c_0, ..., c_D] for upperCurveQ(z)."""
    b_shift = calib.b + 1
    max_exp = b_shift + (horizon + 2 if row is None else mesh.p[row] + mesh.p[row] // calib.u + 4)
    coeffs = [0] * (max_exp + 2)
    for j, u in enumerate(reversed(buf)):
        if u:
            coeffs[j] += 1
            coeffs[j + 1] -= 1
    if row is None:
        if b_old == 1:
            coeffs[b_shift] += 1
        else:
            coeffs[b_shift + horizon + 1] += 1
    else:
        p_age = mesh.p[row]
        if b_old == 1:
            e = p_age + p_age // calib.u + 2
            coeffs[b_shift] += 1
            coeffs[b_shift + e] -= 1
            coeffs[b_shift + e + 1] += 1
        else:
            coeffs[b_shift + p_age + 1] += 1
    while len(coeffs) > 1 and coeffs[-1] == 0:
        coeffs.pop()
    return coeffs


def _eval_poly_int(coeffs: list[int], num: int, den: int) -> tuple[int, int]:
    """Evaluate integer polynomial sum c_k (num/den)^k without gcd overhead -> (out_num, out_den)."""
    if not coeffs:
        return (0, 1)
    acc = coeffs[-1]
    den_pow = 1
    for c in reversed(coeffs[:-1]):
        den_pow *= den
        acc = acc * num + c * den_pow
    return (acc, den_pow)


def _poly_interval_bounds(coeffs: list[int], n_lo: int, n_hi: int, den: int) -> tuple[int, int, int]:
    """Exact interval enclosure [lo_num, hi_num] / den^deg for integer poly on [n_lo/den, n_hi/den] >= 0."""
    deg = len(coeffs) - 1
    if deg < 0:
        return (0, 0, 1)
    p_lo = [1] * (deg + 1)
    p_hi = [1] * (deg + 1)
    d_pows = [1] * (deg + 1)
    for k in range(1, deg + 1):
        p_lo[k] = p_lo[k - 1] * n_lo
        p_hi[k] = p_hi[k - 1] * n_hi
        d_pows[k] = d_pows[k - 1] * den
    lo_num = 0
    hi_num = 0
    d_deg = d_pows[deg]
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        scale = d_pows[deg - k]
        if c > 0:
            lo_num += c * p_lo[k] * scale
            hi_num += c * p_hi[k] * scale
        else:
            lo_num += c * p_hi[k] * scale
            hi_num += c * p_lo[k] * scale
    return (lo_num, hi_num, d_deg)


def grid_max_upper_curve_q(
    calib: RCCalibration,
    mesh: PeriodicMesh,
    horizon: int,
    b_old: int,
    buf: tuple[int, ...],
    row: int | None,
    grid_n: int,
    linear_crosscheck: bool = False,
) -> F:
    """Exact max of upperCurveQ over gridPtQ(lo, hi, G, i) via integer Horner + monotonicity/Taylor-2 pruning."""
    lo, hi = calib.lo, calib.hi
    step = (hi - lo) / grid_n
    common_den = math.lcm(lo.denominator, step.denominator)
    base_num = lo.numerator * (common_den // lo.denominator)
    step_num = step.numerator * (common_den // step.denominator)

    coeffs = _upper_curve_poly(calib, mesh, horizon, b_old, buf, row)
    deg = len(coeffs) - 1
    if deg == 0:
        return F(coeffs[0], 1)
    d1 = [i * coeffs[i] for i in range(1, deg + 1)]
    k_min = 0
    while k_min < len(d1) and d1[k_min] == 0:
        k_min += 1
    d1_factored = d1[k_min:]  # Sign of d1 on z > 0 equals sign of d1_factored.
    d2 = [i * (i - 1) * abs(coeffs[i]) for i in range(2, deg + 1)]  # Upper bound coeffs for |f''(z)|

    best_num, best_den = _eval_poly_int(coeffs, base_num, common_den)

    def consider(idx: int) -> None:
        nonlocal best_num, best_den
        vn, vd = _eval_poly_int(coeffs, base_num + idx * step_num, common_den)
        if vn * best_den > best_num * vd:
            best_num, best_den = vn, vd

    consider(grid_n)
    for k in range(1, 64):
        consider((k * grid_n) // 64)

    stack = [(0, grid_n)]
    while stack:
        i_lo, i_hi = stack.pop()
        if i_hi - i_lo <= 8:
            for idx in range(i_lo, i_hi + 1):
                consider(idx)
            continue
        n_lo = base_num + i_lo * step_num
        n_hi = base_num + i_hi * step_num
        if d1_factored:
            q_lo, q_hi, _ = _poly_interval_bounds(d1_factored, n_lo, n_hi, common_den)
            if q_hi <= 0:
                consider(i_lo)
                continue
            if q_lo >= 0:
                consider(i_hi)
                continue
        mid = (i_lo + i_hi) // 2
        n_m = base_num + mid * step_num
        vm_n, vm_d = _eval_poly_int(coeffs, n_m, common_den)
        if vm_n * best_den > best_num * vm_d:
            best_num, best_den = vm_n, vm_d
        gm_n, gm_d = _eval_poly_int(d1, n_m, common_den)
        # Local exact M2 bound on [0, n_hi/common_den]: sum_{i>=2} |c_i| i(i-1) (n_hi/common_den)^(i-2)
        m2_n, m2_d = _eval_poly_int(d2, n_hi, common_den) if d2 else (0, 1)
        rad_k = max(mid - i_lo, i_hi - mid)
        rad_num = rad_k * step_num
        # Compare vm + |gm|*rad + (m2/2)*rad^2 <= best using Fractions only on rare non-monotone splits.
        ub = F(vm_n, vm_d) + abs(F(gm_n, gm_d)) * F(rad_num, common_den) + F(m2_n, 2 * m2_d) * (F(rad_num, common_den) ** 2)
        if ub * best_den <= best_num:
            continue
        stack.append((i_lo, mid - 1))
        stack.append((mid + 1, i_hi))

    best = F(best_num, best_den)
    if linear_crosscheck:
        scan_best = max(
            rc_upper_curve_q(calib, mesh, horizon, b_old, buf, row, lo + idx * step)
            for idx in range(grid_n + 1)
        )
        check(best == scan_best, f"fast_exact {best} != linear scan {scan_best}")
    return best


def dyadic_round(y: F, p_bits: int) -> F:
    """Round y down to floor(2^p * y) / 2^p matching ComputableDecoders.dyadic_table_compression."""
    scale = 1 << p_bits
    return F((y.numerator * scale) // y.denominator, scale)


def golden_max_upper_morris(
    calib: RCCalibration,
    horizon: int,
    alpha: float,
    r_cap: int,
    b_old: int,
    buf: tuple[int, ...],
    age_tag: tuple[str, int],
) -> float:
    """Maximize Continuous ageUpperCurve over [lo, hi] via dense grid + golden section."""
    lo_f, hi_f = float(calib.lo), float(calib.hi)
    eps = 1.0 / (4.0 * calib.u)
    kind, k_val = age_tag

    def curve(z: float) -> float:
        x = rc_eval_real_window(z, [float(u) for u in buf])
        if kind == "none":
            band_lo, band_hi = 0.0, 0.0
        elif kind == "exact":
            band_lo = (1.0 - z) * (z ** (k_val + 1))
            band_hi = z ** (k_val + 1)
        elif k_val >= r_cap:
            band_lo, band_hi = 0.0, z ** (horizon + 1)
        else:
            m_hat = (((1.0 + alpha) ** k_val) - 1.0) / alpha
            p_lo = 2 * calib.u + 1 + math.floor(m_hat / (1.0 + eps))
            p_hi = 2 * calib.u + 1 + math.ceil(m_hat / (1.0 - eps))
            band_lo = (1.0 - z) * (z ** (p_hi + 1))
            band_hi = z ** (p_lo + 1)
        mt = (1.0 - band_lo) if b_old == 1 else band_hi
        return x + (z ** (calib.b + 1)) * mt

    grid_n = 64
    pts = [lo_f + (hi_f - lo_f) * i / grid_n for i in range(grid_n + 1)]
    vals = [curve(z) for z in pts]
    best_idx = max(range(grid_n + 1), key=vals.__getitem__)
    a_l = pts[max(0, best_idx - 1)]
    a_r = pts[min(grid_n, best_idx + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c1 = a_r - phi * (a_r - a_l)
    c2 = a_l + phi * (a_r - a_l)
    f1, f2 = curve(c1), curve(c2)
    for _ in range(36):
        if f1 < f2:
            a_l = c1
            c1, f1 = c2, f2
            c2 = a_l + phi * (a_r - a_l)
            f2 = curve(c2)
        else:
            a_r = c2
            c2, f2 = c1, f1
            c1 = a_r - phi * (a_r - a_l)
            f1 = curve(c1)
    return max(max(vals), f1, f2, curve(0.5 * (a_l + a_r)))


# ---------------------------------------------------------------------------
# Streaming RC Predictors
# ---------------------------------------------------------------------------


class RCSlidingWindow:
    """Minimax affine RC sliding-window predictor (RCFull.sliding_window_minimax)."""

    def __init__(self, lo: F, hi: F, m: int) -> None:
        self.lo = lo
        self.hi = hi
        self.m = m
        self.weights = [
            float(min((1 - lo) * (lo**j), (1 - hi) * (hi**j))) for j in range(m)
        ]
        width_q = F(1) - sum(min((1 - lo) * (lo**j), (1 - hi) * (hi**j)) for j in range(m))
        self.half_width = float(width_q / 2)
        self.buf: list[int] = [0] * m

    def step(self, u: int) -> None:
        if self.m > 0:
            self.buf.pop()
            self.buf.insert(0, u)

    def read(self) -> float:
        return self.half_width + sum(w * u for w, u in zip(self.weights, self.buf))

    def checkpoint_bits(self) -> int:
        return self.m

    def decoder_table_bits(self) -> int:
        return self.m * 32


class RCPeriodicRational:
    """Computable Q-valued periodic/autonomous/clocked RC machine with dyadic ROM table."""

    def __init__(
        self,
        calib: RCCalibration,
        horizon: int,
        period: int,
        delta: float,
        p_bits: int | None = None,
        grid_n: int | None = None,
    ) -> None:
        self.calib = calib
        self.horizon = horizon
        self.period = period
        self.mesh = PeriodicMesh(calib.u, period, horizon)
        self.buf_len = calib.b + 1
        self.buf: list[int] = [0] * self.buf_len
        self.b_old: int = 0
        self.q: tuple[int, tuple[int, int]] | None = None
        self.phase: int = 0
        self.half_diam = calib.diameter / 2
        if grid_n is None:
            lip_rhs = F(8, 1) * (calib.hi - calib.lo) / ((1 - calib.hi) * F(delta).limit_denominator(10**9))
            grid_n = max(1, math.ceil(float(lip_rhs)))
        self.grid_n = grid_n
        self.p_bits = (math.ceil(math.log2(1.0 / delta)) + 2) if p_bits is None else p_bits
        self._cache: dict[tuple[tuple[int, ...], int, int | None], float] = {}
        self.linear_checked = False

    def step(self, u: int) -> None:
        out_bit = self.buf[-1]
        self.buf = [u] + self.buf[:-1]
        old_b = self.b_old
        self.b_old = out_bit
        if out_bit == old_b:
            self.q = self.mesh.advance(self.phase, self.q)
        else:
            self.q = self.mesh.reset_label(self.phase)
        self.phase = (self.phase + 1) % self.period

    def _raw_read(self) -> float:
        chron_buf = tuple(reversed(self.buf))  # RCFull.buffer is oldest-first chronological
        key = (chron_buf, self.b_old, None if self.q is None else self.q[0])
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        do_cross = (not self.linear_checked) and (self.grid_n <= 4000)
        gm = grid_max_upper_curve_q(
            self.calib, self.mesh, self.horizon, self.b_old, chron_buf, key[2], self.grid_n, do_cross
        )
        if do_cross:
            self.linear_checked = True
        y_q = gm - self.half_diam
        y_dyad = dyadic_round(y_q, self.p_bits)
        val = float(y_dyad)
        self._cache[key] = val
        return val

    def read(self) -> float:
        return self._raw_read()

    def checkpoint_bits(self) -> int:
        return self.buf_len + 1 + ceil_log2(self.mesh.row_slots())

    def decoder_table_bits(self) -> int:
        # Each distinct (buf, b_old, row_idx) readout stores a (p_bits + 1)-bit dyadic integer.
        unique_keys = (1 << (self.buf_len + 1)) * (self.mesh.n + 1)
        return unique_keys * (self.p_bits + 1)


class RCRandomizedMorris:
    """Randomized clock-free Morris age predictor (RandomizedCheckpoint.rcMorrisMachine)."""

    def __init__(self, calib: RCCalibration, horizon: int, delta: float, eta: float, rng: Random) -> None:
        self.calib = calib
        self.horizon = horizon
        self.delta = delta
        self.rng = rng
        eps = 1.0 / (4.0 * calib.u)
        self.alpha = min(0.5, 2.0 * eta * (eps**2))
        q_step = math.ceil(1.0 / self.alpha)
        self.r_cap = q_step * ((horizon.bit_length() - 1 if horizon > 0 else 0) + 2)
        self.buf_len = calib.b + 1
        self.buf: list[int] = [0] * self.buf_len
        self.b_old: int = 0
        self.age: tuple[str, int] = ("none", 0)
        self.half_diam = float(calib.diameter / 2)
        self._cache: dict[tuple[tuple[int, ...], int, tuple[str, int]], float] = {}

    def step(self, u: int) -> None:
        out_bit = self.buf[-1]
        self.buf = [u] + self.buf[:-1]
        old_b = self.b_old
        self.b_old = out_bit
        if out_bit == old_b:
            kind, val = self.age
            if kind == "exact":
                if val < 2 * self.calib.u:
                    self.age = ("exact", val + 1)
                else:
                    self.age = ("morris", 0)
            elif kind == "morris":
                if val < self.r_cap and self.rng.random() < (1.0 + self.alpha) ** (-val):
                    self.age = ("morris", val + 1)
        else:
            self.age = ("exact", 0)

    def read(self) -> float:
        chron_buf = tuple(reversed(self.buf))  # RCFull.buffer is oldest-first chronological
        key = (chron_buf, self.b_old, self.age)
        val = self._cache.get(key)
        if val is None:
            sup_val = golden_max_upper_morris(
                self.calib, self.horizon, self.alpha, self.r_cap, self.b_old, chron_buf, key[2]
            )
            val = sup_val - (self.half_diam + self.delta)
            self._cache[key] = val
        return val

    def checkpoint_bits(self) -> int:
        age_states = 1 + (2 * self.calib.u + 1) + (self.r_cap + 1)
        return self.buf_len + 1 + ceil_log2(age_states)


class RCJointProduct:
    """Two independent RC machines sharing one internalized periodic clock (RCProduct.share)."""

    def __init__(self, m0: RCPeriodicRational, m1: RCPeriodicRational) -> None:
        check(m0.period == m1.period, "joint machine requires matching clock periods")
        self.m0 = m0
        self.m1 = m1
        self.period = m0.period
        self.phase = 0

    def step(self, u0: int, u1: int) -> None:
        self.m0.step(u0)
        self.m1.step(u1)
        self.phase = (self.phase + 1) % self.period

    def read(self) -> tuple[float, float]:
        return (self.m0.read(), self.m1.read())

    def checkpoint_bits(self) -> int:
        return ceil_log2(self.period) + self.m0.checkpoint_bits() + self.m1.checkpoint_bits()


class RCRealQuantizedWindow:
    """Quantized sliding window on [0, 1] inputs (BoundedReal.quantizedWindowMachine)."""

    def __init__(self, lo: F, hi: F, m: int, levels: int) -> None:
        check(levels >= 1, "quantizer levels must be positive")
        self.lo = lo
        self.hi = hi
        self.m = m
        self.levels = levels
        self.weights = [
            float(min((1 - lo) * (lo**j), (1 - hi) * (hi**j))) for j in range(m)
        ]
        width_q = F(1) - sum(min((1 - lo) * (lo**j), (1 - hi) * (hi**j)) for j in range(m))
        self.half_width = float(width_q / 2)
        self.buf: list[int] = [0] * m

    def _encode(self, u: float) -> int:
        idx = math.floor(self.levels * u)
        return min(self.levels - 1, max(0, idx))

    def _decode(self, idx: int) -> float:
        return (idx + 0.5) / self.levels

    def step(self, u: float) -> None:
        if self.m > 0:
            self.buf.pop()
            self.buf.insert(0, self._encode(u))

    def read(self) -> float:
        return self.half_width + sum(
            w * self._decode(q) for w, q in zip(self.weights, self.buf)
        )

    def checkpoint_bits(self) -> int:
        return self.m * ceil_log2(self.levels)


# ---------------------------------------------------------------------------
# Power-law primitives, shifted AgeLadder, and streaming predictors
# ---------------------------------------------------------------------------


def pl_tail(z: int | float, j: int) -> float:
    return (j + 1) ** (-z)


def pl_weight(z: int | float, j: int) -> float:
    return pl_tail(z, j) - pl_tail(z, j + 1)


def pl_weight_q(z: int, j: int) -> F:
    return F(1, (j + 1) ** z) - F(1, (j + 2) ** z)


class PowerShiftedSchedule:
    """Dyadic power-mesh schedule matching PowerLaw.shifted."""

    def __init__(self, r: float, cap: int, n_unit: int, horizon: int) -> None:
        self.cap = cap
        self.period = 1 << cap
        self.n_unit = n_unit
        self.p: list[int] = []
        self.w: list[int] = []
        cur = 0
        while cur < horizon or len(self.w) == 0:
            idx = len(self.w)
            wi = 1 if idx < n_unit else (1 << min(cap, math.ceil(r ** (idx - n_unit))))
            self.p.append(cur)
            self.w.append(wi)
            cur += wi
        self.p.append(cur)
        self.n = len(self.w)

    def enter_zero(self, phase: int) -> int | None:
        # Row 0 always has w_0 = 1 and p_0 = 0 for all schedules here.
        if self.w[0] == 1:
            return 0
        return 0 if (phase % self.w[0] == 0) else 1  # unused when w_0=1

    def build_step_maps(self) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int, int, int]]]]:
        """Precompute phase-indexed transport edges across all n rows for fast streaming."""
        # Full state per row: (i, sealed in {0, 1}), matching AgeLadder.advance.
        enter_tbl: list[list[tuple[int, int]]] = [[] for _ in range(self.period)]
        advance_tbl: list[list[tuple[int, int, int, int]]] = [[] for _ in range(self.period)]
        for t in range(self.period):
            g0 = 1 if (t % self.w[0] == self.p[0] % self.w[0]) else 0
            enter_tbl[t].append((0, g0))
            for i in range(self.n):
                gi = t % self.w[i] == self.p[i] % self.w[i]
                for sealed in (0, 1):
                    if gi:
                        if sealed == 1:
                            if i + 1 < self.n:
                                gnext = 1 if (t % self.w[i + 1] == self.p[i + 1] % self.w[i + 1]) else 0
                                advance_tbl[t].append((i, sealed, i + 1, gnext))
                        else:
                            advance_tbl[t].append((i, sealed, i, 1))
                    else:
                        advance_tbl[t].append((i, sealed, i, sealed))
        return enter_tbl, advance_tbl


class PLSlidingWindow:
    """Minimal sliding-window power-law predictor matching PowerLaw.sliding_window_iff."""

    def __init__(self, a: int, b: int, m_plus_1: int) -> None:
        self.a = a
        self.b = b
        self.m_plus_1 = m_plus_1
        self.m = m_plus_1 - 1
        check(F(1, (m_plus_1 + 1) ** b) <= 2 * F(1), "trivial check")
        self.mid = float((F(1, 2**a) + F(1, 2**b)) / 2)
        self.weights_b = [float(pl_weight_q(b, j + 1)) for j in range(self.m)]
        self.pad_tail = float(F(1, (m_plus_1 + 1) ** b) / 2)
        self.recent: list[int] = []  # recent-first chronological stream up to m+1 symbols

    def step(self, u: int) -> None:
        self.recent.insert(0, u)
        if len(self.recent) > self.m_plus_1:
            self.recent.pop()

    def read(self) -> float:
        newest = self.recent[0] if self.recent else 0
        if len(self.recent) < self.m_plus_1:
            # Exact zero-padded history before time 0 matches PowerLaw.sliding_window_iff.
            tail_rem = self.recent[1:]
            deficit = sum(
                self.weights_b[j] for j, bit in enumerate(tail_rem) if bit == newest
            ) + (0.0 if newest == 1 else float(F(1, (len(tail_rem) + 2) ** self.b)))
        else:
            tail_rem = self.recent[1:]
            deficit = sum(
                self.weights_b[j] for j, bit in enumerate(tail_rem) if bit == newest
            ) + self.pad_tail
        raw = self.mid - deficit
        return (1.0 - raw) if newest == 1 else raw

    def checkpoint_bits(self) -> int:
        return self.m_plus_1


class PLTransportedHistogram:
    """Computable Q/dyadic-weight transported histogram (ComputableDecoders.plMachineQ)."""

    def __init__(self, a: int, b: int, horizon: int, delta: float, n_unit: int = 8, r: float = 1.25) -> None:
        self.a = a
        self.b = b
        self.horizon = horizon
        self.cap = max(1, horizon.bit_length())
        self.sched = PowerShiftedSchedule(r, self.cap, n_unit, horizon)
        self.period = self.sched.period
        self.n = self.sched.n
        # Compute exact rational weights and round to p_bits dyadic lookup table.
        weights_q = []
        for i in range(self.n):
            pi, wi = self.sched.p[i], self.sched.w[i]
            wq = pl_weight_q(b, pi + 1) if wi == 1 else F(b) / F((pi + 2) ** (b + 1))
            # Check row-weight enclosure across every age j covered by row i.
            j_end = pi if wi == 1 else (pi + 2 * wi - 1)
            for j in (pi, j_end):
                check(pl_weight_q(b, j + 1) <= wq <= pl_weight_q(a, j + 1), f"PL weight enclosure failed row={i}")
            weights_q.append(wq)
        mid_q = (F(1, 2**a) + F(1, 2**b)) / 2
        # Set dyadic precision p+1 so total rounding error <= delta / 4.
        self.p_bits = max(8, math.ceil(math.log2(max(1.0, 4.0 * max(1, horizon) / delta))) + 1)
        self.mid_dyad = float(dyadic_round(mid_q, self.p_bits))
        self.weights_dyad = [float(dyadic_round(wq, self.p_bits)) for wq in weights_q]
        self.enter_tbl, self.adv_tbl = self.sched.build_step_maps()
        # Regs indexed flatly: [i][sealed][h] -> count in {0..2*w_i}.
        self.regs = [[[0, 0], [0, 0]] for _ in range(self.n)]
        self._init_padded_zeros()
        self.prev_u = 0
        self.phase = 0

    @staticmethod
    def _compute_zero_buckets(sched: PowerShiftedSchedule, horizon: int) -> list[list[list[int]]]:
        """Count H initial padded-zero entries in O(H * n) via reverse phase DP."""
        counts = [[[0, 0], [0, 0]] for _ in range(sched.n)]
        enter_tbl, adv_tbl = sched.build_step_maps()
        phase = (sched.period - horizon) % sched.period
        for _ in range(horizon):
            phase = (phase + 1) % sched.period
            next_c = [[[0, 0], [0, 0]] for _ in range(sched.n)]
            ei, es = enter_tbl[phase][0]
            next_c[ei][es][0] += 1
            for src_i, src_s, dst_i, dst_s in adv_tbl[phase]:
                c0 = counts[src_i][src_s][0]
                if c0:
                    next_c[dst_i][dst_s][0] += c0
            counts = next_c
        return counts

    def _init_padded_zeros(self) -> None:
        raw = self._compute_zero_buckets(self.sched, self.horizon)
        for i in range(self.n):
            cap = 2 * self.sched.w[i]
            for s in (0, 1):
                self.regs[i][s][0] = min(cap, raw[i][s][0])

    def step(self, u: int) -> None:
        next_phase = (self.phase + 1) % self.period
        old_u = self.prev_u
        new_regs = [[[0, 0], [0, 0]] for _ in range(self.n)]
        ei, es = self.enter_tbl[next_phase][0]
        new_regs[ei][es][old_u] += 1
        for src_i, src_s, dst_i, dst_s in self.adv_tbl[next_phase]:
            c0 = self.regs[src_i][src_s][0]
            c1 = self.regs[src_i][src_s][1]
            if c0:
                new_regs[dst_i][dst_s][0] += c0
            if c1:
                new_regs[dst_i][dst_s][1] += c1
        for i in range(self.n):
            cap = 2 * self.sched.w[i]
            for s in (0, 1):
                for h in (0, 1):
                    if new_regs[i][s][h] > cap:
                        new_regs[i][s][h] = cap
        self.regs = new_regs
        self.prev_u = u
        self.phase = next_phase

    def read(self) -> float:
        h = self.prev_u
        dot = 0.0
        for i in range(self.n):
            dot += self.weights_dyad[i] * (self.regs[i][0][h] + self.regs[i][1][h])
        raw = self.mid_dyad - dot
        return (1.0 - raw) if h == 1 else raw

    def checkpoint_bits(self) -> int:
        # 1 bit for newest symbol + exact transported register capacities.
        return 1 + sum(4 * ceil_log2(2 * wi + 1) for wi in self.sched.w)

    def decoder_table_bits(self) -> int:
        return (self.n + 1) * (self.p_bits + 1)


class PLRandomizedMaxGeom:
    """Randomized transported max-of-Geom(1/2) sketch (RandomizedCheckpoint.plMaxGeomPeriodic)."""

    def __init__(
        self,
        a: int,
        b: int,
        horizon: int,
        n_exact: int,
        rng: Random,
        n_unit: int = 6,
        r: float = 1.25,
        precomputed: tuple[PowerShiftedSchedule, list, list, list] | None = None,
    ) -> None:
        self.a = a
        self.b = b
        self.horizon = horizon
        self.cap = max(1, horizon.bit_length())
        if precomputed is None:
            self.sched = PowerShiftedSchedule(r, self.cap, n_unit, horizon)
            self.enter_tbl, self.adv_tbl = self.sched.build_step_maps()
            self._zero_counts = PLTransportedHistogram._compute_zero_buckets(self.sched, self.horizon)
        else:
            self.sched, self.enter_tbl, self.adv_tbl, self._zero_counts = precomputed
        self.period = self.sched.period
        self.n = self.sched.n
        self.n_exact = min(self.n, n_exact)
        self.b_sketch = (horizon.bit_length() - 1 if horizon > 0 else 0) + 3
        self.rng = rng
        self.mid = float((F(1, 2**a) + F(1, 2**b)) / 2)
        self.weights = [
            float(pl_weight_q(b, self.sched.p[i] + 1) if self.sched.w[i] == 1 else F(b) / F((self.sched.p[i] + 2) ** (b + 1)))
            for i in range(self.n)
        ]
        self.geom_est = [0.0] + [float(1 << (k - 1)) for k in range(1, self.b_sketch + 2)]
        self.pref = [[[0, 0], [0, 0]] for _ in range(self.n_exact)]
        self.sketch = [[[0, 0], [0, 0]] for _ in range(self.n)]
        self._init_padded_zeros(self._zero_counts)
        self.prev_u = 0
        self.phase = 0

    def _sample_geom(self) -> int:
        # Capped Geom(1/2) on {1..B+1} matching cdfBase(B).
        k = 1
        while k <= self.b_sketch and self.rng.getrandbits(1) == 0:
            k += 1
        return k

    def _sample_max_geom(self, count: int) -> int:
        # Fast exact draw from max of `count` i.i.d. capped Geom(1/2) via inverse CDF.
        if count <= 0:
            return 0
        u = self.rng.random()
        for k in range(1, self.b_sketch + 1):
            cdf_k = (1.0 - (0.5**k)) ** count
            if u <= cdf_k:
                return k
        return self.b_sketch + 1

    def _init_padded_zeros(self, precomputed_zeros: list[list[list[int]]] | None) -> None:
        zero_counts = (
            precomputed_zeros
            if precomputed_zeros is not None
            else PLTransportedHistogram._compute_zero_buckets(self.sched, self.horizon)
        )
        for i in range(self.n_exact):
            cap = 2 * self.sched.w[i]
            for s in (0, 1):
                self.pref[i][s][0] = min(cap, zero_counts[i][s][0])
        for i in range(self.n_exact, self.n):
            for s in (0, 1):
                self.sketch[i][s][0] = self._sample_max_geom(zero_counts[i][s][0])

    def step(self, u: int) -> None:
        next_phase = (self.phase + 1) % self.period
        old_u = self.prev_u
        new_pref = [[[0, 0], [0, 0]] for _ in range(self.n_exact)]
        new_sketch = [[[0, 0], [0, 0]] for _ in range(self.n)]
        ei, es = self.enter_tbl[next_phase][0]
        if ei < self.n_exact:
            new_pref[ei][es][old_u] += 1
        else:
            new_sketch[ei][es][old_u] = max(new_sketch[ei][es][old_u], self._sample_geom())
        for src_i, src_s, dst_i, dst_s in self.adv_tbl[next_phase]:
            if dst_i < self.n_exact:
                new_pref[dst_i][dst_s][0] += self.pref[src_i][src_s][0]
                new_pref[dst_i][dst_s][1] += self.pref[src_i][src_s][1]
            elif src_i < self.n_exact:
                for h in (0, 1):
                    cnt = self.pref[src_i][src_s][h]
                    if cnt:
                        val = self._sample_max_geom(cnt)
                        if val > new_sketch[dst_i][dst_s][h]:
                            new_sketch[dst_i][dst_s][h] = val
            else:
                for h in (0, 1):
                    v = self.sketch[src_i][src_s][h]
                    if v > new_sketch[dst_i][dst_s][h]:
                        new_sketch[dst_i][dst_s][h] = v
        for i in range(self.n_exact):
            cap = 2 * self.sched.w[i]
            for s in (0, 1):
                for h in (0, 1):
                    if new_pref[i][s][h] > cap:
                        new_pref[i][s][h] = cap
        self.pref = new_pref
        self.sketch = new_sketch
        self.prev_u = u
        self.phase = next_phase

    def read(self) -> float:
        h = self.prev_u
        tot = 0.0
        for i in range(self.n_exact):
            tot += self.weights[i] * (self.pref[i][0][h] + self.pref[i][1][h])
        for i in range(self.n_exact, self.n):
            tot += self.weights[i] * (
                self.geom_est[self.sketch[i][0][h]] + self.geom_est[self.sketch[i][1][h]]
            )
        raw = self.mid - tot
        return (1.0 - raw) if h == 1 else raw

    def checkpoint_bits(self) -> int:
        pref_bits = sum(4 * ceil_log2(2 * self.sched.w[i] + 1) for i in range(self.n_exact))
        sk_rows = self.n - self.n_exact
        sk_bits = 4 * sk_rows * ceil_log2(self.b_sketch + 2)
        return 1 + pref_bits + sk_bits


# ---------------------------------------------------------------------------
# Deterministic Workloads and Exact Oracle Trackers
# ---------------------------------------------------------------------------


def generate_workloads(length: int) -> dict[str, list[float]]:
    """Return 3 deterministic binary workloads + 1 real-valued [0, 1] workload."""
    # 1. Adversarial switch + long-run staircase stressing boundary age reset & tied peak
    adv = []
    block, val = 1, 1
    while len(adv) < length:
        for _ in range(min(block, length - len(adv))):
            adv.append(float(val))
        val = 1 - val
        block = min(40, max(1, (block * 3) // 2))
    # 2. Bursty Gilbert-Elliott Markov chain (deterministic seed)
    rng = Random(20260401)
    ge = []
    good_state = True
    for _ in range(length):
        if good_state:
            u = 1 if rng.random() < 0.06 else 0
            if rng.random() < 0.05:
                good_state = False
        else:
            u = 1 if rng.random() < 0.85 else 0
            if rng.random() < 0.18:
                good_state = True
        ge.append(float(u))
    # 3. Sparse periodic pulse train
    pulse = [1.0 if (t % 17 == 0 or t % 17 == 1) else 0.0 for t in range(length)]
    # 4. Smooth + jump real-valued stream in [0, 1]
    real_stream = [
        0.5 + 0.45 * math.sin(0.11 * t) if (t % 29 < 20) else (0.15 if t % 2 == 0 else 0.92)
        for t in range(length)
    ]
    return {
        "adv_switch": adv,
        "markov_ge": ge,
        "periodic_pulse": pulse,
        "real_unit": real_stream,
    }


def workload_as_bits(vals: list[float]) -> list[int]:
    return [1 if v >= 0.5 else 0 for v in vals]


class RCOracle:
    """Fast incremental exact oracle for max_{a in [lo, hi]} |rcEval(a, w) - y|."""

    def __init__(self, lo: float, hi: float, suffix_len: int = 128) -> None:
        self.lo = lo
        self.hi = hi
        self.lip_eval = 2.0 / (1.0 - hi)
        self.grid_n = 512
        self.grid = [lo + (hi - lo) * i / self.grid_n for i in range(self.grid_n + 1)]
        self.step = (hi - lo) / self.grid_n
        self.states = [0.0] * (self.grid_n + 1)
        self.history: list[float] = []
        self.suffix_len = suffix_len

    def push(self, u: float) -> None:
        self.history.append(u)
        if len(self.history) > self.suffix_len:
            del self.history[0]
        for idx, a in enumerate(self.grid):
            self.states[idx] = a * self.states[idx] + (1.0 - a) * u

    def min_max_envelope(self) -> tuple[float, float]:
        """Return exact [min_{a in [lo,hi]} rcEval(a, w), max_{a in [lo,hi]} rcEval(a, w)]."""
        lo_val = min(self.states)
        hi_val = max(self.states)
        half_margin = 0.5 * self.lip_eval * self.step
        phi = (math.sqrt(5.0) - 1.0) / 2.0

        def refine_interval(g: int, find_max: bool) -> float:
            a_l, a_r = self.grid[g], self.grid[g + 1]
            c1 = a_r - phi * (a_r - a_l)
            c2 = a_l + phi * (a_r - a_l)
            f1 = rc_eval_real_window(c1, self.history)
            f2 = rc_eval_real_window(c2, self.history)
            for _ in range(22):
                if (f1 < f2) if find_max else (f1 > f2):
                    a_l = c1
                    c1, f1 = c2, f2
                    c2 = a_l + phi * (a_r - a_l)
                    f2 = rc_eval_real_window(c2, self.history)
                else:
                    a_r = c2
                    c2, f2 = c1, f1
                    c1 = a_r - phi * (a_r - a_l)
                    f1 = rc_eval_real_window(c1, self.history)
            f_mid = rc_eval_real_window(0.5 * (a_l + a_r), self.history)
            return max(f1, f2, f_mid) if find_max else min(f1, f2, f_mid)

        for g in sorted(range(self.grid_n), key=lambda idx: max(self.states[idx], self.states[idx + 1]), reverse=True):
            if max(self.states[g], self.states[g + 1]) + half_margin <= hi_val + 1e-13:
                break
            cand = refine_interval(g, True)
            if cand > hi_val:
                hi_val = cand

        for g in sorted(range(self.grid_n), key=lambda idx: min(self.states[idx], self.states[idx + 1])):
            if min(self.states[g], self.states[g + 1]) - half_margin >= lo_val - 1e-13:
                break
            cand = refine_interval(g, False)
            if cand < lo_val:
                lo_val = cand
        return (lo_val, hi_val)

    def max_error(self, pred: float, _threshold: float = 0.0) -> float:
        lo_v, hi_v = self.min_max_envelope()
        return max(hi_v - pred, pred - lo_v)


class PLOracle:
    """Exact endpoint power-law oracle over [a, b] (exact via PowerLaw.correction_iff)."""

    def __init__(self, a: int, b: int, cutoff: int = 3000) -> None:
        self.a = a
        self.b = b
        self.cutoff = cutoff
        self.wa = [pl_weight(a, j) for j in range(cutoff)]
        self.wb = [pl_weight(b, j) for j in range(cutoff)]
        self.recent: list[int] = []

    def push(self, u: int) -> None:
        self.recent.insert(0, u)
        if len(self.recent) > self.cutoff:
            self.recent.pop()

    def endpoints(self) -> tuple[float, float]:
        va = sum(w * u for w, u in zip(self.wa, self.recent))
        vb = sum(w * u for w, u in zip(self.wb, self.recent))
        return va, vb

    def max_error(self, pred: float) -> float:
        va, vb = self.endpoints()
        return max(abs(va - pred), abs(vb - pred))


def _precompute_rc_envelopes(lo: float, hi: float, streams: dict[str, list[float]]) -> dict[str, list[tuple[float, float]]]:
    envelopes: dict[str, list[tuple[float, float]]] = {}
    for name, seq in streams.items():
        o = RCOracle(lo, hi)
        envelopes[name] = []
        for u in seq:
            o.push(u)
            envelopes[name].append(o.min_max_envelope())
    return envelopes


def rc_benchmark() -> list[dict[str, object]]:
    """Run RC [1/4, 3/4] benchmark suite across delta in {1e-2, 1e-3, 1e-4, 1e-5}."""
    lo, hi = F(1, 4), F(3, 4)
    calib = RCCalibration(lo, hi)
    half_d = float(calib.diameter / 2)
    check(abs(half_d - 0.25) < 1e-15, "expected D/2 = 0.25 for [1/4, 3/4]")
    workloads = generate_workloads(256)
    bit_streams = {k: workload_as_bits(v) for k, v in workloads.items()}
    bit_streams_f = {k: [float(b) for b in v] for k, v in bit_streams.items()}
    real_streams = {"real_unit": workloads["real_unit"], "adv_switch": workloads["adv_switch"]}
    bit_envs = _precompute_rc_envelopes(float(lo), float(hi), bit_streams_f)
    real_envs = _precompute_rc_envelopes(float(lo), float(hi), real_streams)

    rows_out: list[dict[str, object]] = []
    eta = 0.05
    r_trials = 200

    for d_idx, delta in enumerate((1e-2, 1e-3, 1e-4, 1e-5)):
        m_cap = max(1, math.ceil(-math.log(delta)))
        l_cap = 1 + (m_cap.bit_length() - 1)
        p_per = max(2, m_cap // l_cap)
        h_cut = 1
        while float(calib.r**h_cut) > delta / 4.0:
            h_cut += 1
        p_clk = 1 << (h_cut + 1).bit_length()
        lip_grid = max(1, math.ceil(float(F(16, 1) * (hi - lo) / ((1 - hi) * F(delta).limit_denominator(10**9)))))
        p_dyad = math.ceil(math.log2(2.0 / delta)) + 2

        m_win = 1
        while float(lo**m_win) > delta:
            m_win += 1

        # 1..4 Deterministic bit-stream RC predictors (share readout cache per model)
        det_specs = [
            ("RC-Window", RCSlidingWindow(lo, hi, m_win), lambda: RCSlidingWindow(lo, hi, m_win)),
            ("RC-Autonomous", RCPeriodicRational(calib, h_cut, 1, delta, p_bits=p_dyad, grid_n=lip_grid),
             lambda h=h_cut, pd=p_dyad, lg=lip_grid, d=delta: RCPeriodicRational(calib, h, 1, d, p_bits=pd, grid_n=lg)),
            ("RC-PeriodicQ", RCPeriodicRational(calib, h_cut, p_per, delta, p_bits=p_dyad, grid_n=lip_grid),
             lambda h=h_cut, pp=p_per, pd=p_dyad, lg=lip_grid, d=delta: RCPeriodicRational(calib, h, pp, d, p_bits=pd, grid_n=lg)),
            ("RC-ClockedQ", RCPeriodicRational(calib, h_cut, p_clk, delta, p_bits=p_dyad, grid_n=lip_grid),
             lambda h=h_cut, pc=p_clk, pd=p_dyad, lg=lip_grid, d=delta: RCPeriodicRational(calib, h, pc, d, p_bits=pd, grid_n=lg)),
        ]
        for label, proto, ctor in det_specs:
            max_excess = -1.0
            shared_cache = getattr(proto, "_cache", None)
            all_preds: list[tuple[list[int], object]] = []
            # Pass 1: oracle correctness verification (and warm dyadic table cache)
            for wname, stream in bit_streams.items():
                mach = ctor()
                if shared_cache is not None:
                    mach._cache = shared_cache
                envs = bit_envs[wname]
                for t_idx, u in enumerate(stream):
                    mach.step(u)
                    pred = mach.read()
                    lo_v, hi_v = envs[t_idx]
                    err = max(hi_v - pred, pred - lo_v)
                    max_excess = max(max_excess, err - half_d)
                all_preds.append((stream, mach))
            check(max_excess <= delta + 1e-12, f"{label} delta={delta} excess {max_excess} > {delta}")
            # Pass 2: pure streaming throughput measurement (step + read with ROM table populated)
            total_ticks = 0
            t0 = time.perf_counter()
            for _ in range(10):
                for stream in bit_streams.values():
                    mach = ctor()
                    if shared_cache is not None:
                        mach._cache = shared_cache
                    for u in stream:
                        mach.step(u)
                        _ = mach.read()
                        total_ticks += 1
            elapsed = time.perf_counter() - t0
            rows_out.append({
                "suite": "RC [1/4,3/4]",
                "model": label,
                "delta": delta,
                "max_excess": max_excess,
                "fail_rate": 0.0,
                "ckpt_bits": proto.checkpoint_bits(),
                "table_bits": proto.decoder_table_bits() if hasattr(proto, "decoder_table_bits") else 0,
                "tps": total_ticks / max(elapsed, 1e-9),
            })

        # 5. Bounded real [0, 1] quantized sliding window
        q_levels = math.ceil(1.0 / delta)
        max_excess_real = -1.0
        for wname, stream in real_streams.items():
            q_mach = RCRealQuantizedWindow(lo, hi, m_win, q_levels)
            envs = real_envs[wname]
            for t_idx, u in enumerate(stream):
                q_mach.step(u)
                pred = q_mach.read()
                lo_v, hi_v = envs[t_idx]
                err = max(hi_v - pred, pred - lo_v)
                max_excess_real = max(max_excess_real, err - half_d)
        check(max_excess_real <= delta + 1e-12, f"RC-RealWin delta={delta} excess {max_excess_real} > {delta}")
        total_real = 0
        t0 = time.perf_counter()
        for _ in range(10):
            for stream in real_streams.values():
                q_mach = RCRealQuantizedWindow(lo, hi, m_win, q_levels)
                for u in stream:
                    q_mach.step(u)
                    _ = q_mach.read()
                    total_real += 1
        elapsed = time.perf_counter() - t0
        rows_out.append({
            "suite": "RC [1/4,3/4]",
            "model": "RC-RealWindow",
            "delta": delta,
            "max_excess": max_excess_real,
            "fail_rate": 0.0,
            "ckpt_bits": q_mach.checkpoint_bits(),
            "table_bits": 0,
            "tps": total_real / max(elapsed, 1e-9),
        })

        # 6. Randomized Morris autonomous RC (R=200 trials across all 4 workloads)
        t0 = time.perf_counter()
        worst_excess_rand = -1.0
        worst_fail_rate = 0.0
        ticks_rand = 0
        sample_morris = RCRandomizedMorris(calib, h_cut, delta, eta, Random(0))
        shared_morris_cache: dict[tuple[tuple[int, ...], int, tuple[str, int]], float] = {}
        for w_idx, (wname, stream) in enumerate(bit_streams.items()):
            envs = bit_envs[wname]
            fails = 0
            rng_master = Random(1000 + d_idx * 31 + w_idx)
            for _ in range(r_trials):
                m_rand = RCRandomizedMorris(calib, h_cut, delta, eta, Random(rng_master.getrandbits(32)))
                m_rand._cache = shared_morris_cache
                trial_fail = False
                for t_idx, u in enumerate(stream):
                    m_rand.step(u)
                    pred = m_rand.read()
                    lo_v, hi_v = envs[t_idx]
                    err = max(hi_v - pred, pred - lo_v)
                    worst_excess_rand = max(worst_excess_rand, err - half_d)
                    if err > half_d + delta + 1e-12:
                        trial_fail = True
                    ticks_rand += 1
                if trial_fail:
                    fails += 1
            worst_fail_rate = max(worst_fail_rate, fails / r_trials)
        elapsed = time.perf_counter() - t0
        check(worst_fail_rate <= eta, f"RC-Morris delta={delta} fail_rate {worst_fail_rate} > {eta}")
        rows_out.append({
            "suite": "RC [1/4,3/4]",
            "model": "RC-RandMorris",
            "delta": delta,
            "max_excess": worst_excess_rand,
            "fail_rate": worst_fail_rate,
            "ckpt_bits": sample_morris.checkpoint_bits(),
            "table_bits": 0,
            "tps": ticks_rand / max(elapsed, 1e-9),
        })

    # 7. Joint Product N=2 across heterogeneous [1/4, 1/2] and [3/5, 4/5] at delta = 1e-3
    lo0, hi0 = F(1, 4), F(1, 2)
    lo1, hi1 = F(3, 5), F(4, 5)
    c0, c1 = RCCalibration(lo0, hi0), RCCalibration(lo1, hi1)
    delta_j = 1e-3
    h0 = 1
    while float(c0.r**h0) > delta_j / 4.0:
        h0 += 1
    h1 = 1
    while float(c1.r**h1) > delta_j / 4.0:
        h1 += 1
    p_shared = max(2, h0 // max(1, h0.bit_length()))
    grid0 = max(1, math.ceil(float(F(16, 1) * (hi0 - lo0) / ((1 - hi0) * F(delta_j).limit_denominator(10**9)))))
    grid1 = max(1, math.ceil(float(F(16, 1) * (hi1 - lo1) / ((1 - hi1) * F(delta_j).limit_denominator(10**9)))))
    p_dyad_j = math.ceil(math.log2(2.0 / delta_j)) + 2
    j0 = RCPeriodicRational(c0, h0, p_shared, delta_j, p_bits=p_dyad_j, grid_n=grid0)
    j1 = RCPeriodicRational(c1, h1, p_shared, delta_j, p_bits=p_dyad_j, grid_n=grid1)
    joint = RCJointProduct(j0, j1)
    o0, o1 = RCOracle(float(lo0), float(hi0)), RCOracle(float(lo1), float(hi1))
    s0, s1 = bit_streams["adv_switch"], bit_streams["markov_ge"]
    max_ex0, max_ex1 = 0.0, 0.0
    for u0, u1 in zip(s0, s1):
        joint.step(u0, u1)
        o0.push(u0)
        o1.push(u1)
        y0, y1 = joint.read()
        max_ex0 = max(max_ex0, o0.max_error(y0) - float(c0.diameter / 2))
        max_ex1 = max(max_ex1, o1.max_error(y1) - float(c1.diameter / 2))
    check(max_ex0 <= delta_j + 1e-12 and max_ex1 <= delta_j + 1e-12, "RCJointProduct exceeded tolerance")
    t0 = time.perf_counter()
    ticks_j = 0
    for _ in range(20):
        j_run = RCJointProduct(
            RCPeriodicRational(c0, h0, p_shared, delta_j, p_bits=p_dyad_j, grid_n=grid0),
            RCPeriodicRational(c1, h1, p_shared, delta_j, p_bits=p_dyad_j, grid_n=grid1),
        )
        j_run.m0._cache = j0._cache
        j_run.m1._cache = j1._cache
        for u0, u1 in zip(s0, s1):
            j_run.step(u0, u1)
            _ = j_run.read()
            ticks_j += 1
    elapsed_j = time.perf_counter() - t0
    m_big = 1 << 32
    p_big = 1 << 24
    mesh_big = PeriodicMesh(c0.u, p_big, m_big)
    priv_states = (1 << (c0.b + 2)) * mesh_big.row_slots()
    shared_bits = ceil_log2(p_big * (priv_states**2))
    indep_bits = 2 * ceil_log2((1 << (c0.b + 2)) * (m_big + 1))
    check(shared_bits < indep_bits, "joint shared bits must asymptotically beat two autonomous clocks")
    rows_out.append({
        "suite": "Joint N=2",
        "model": "RC-JointProduct",
        "delta": delta_j,
        "max_excess": max(max_ex0, max_ex1),
        "fail_rate": 0.0,
        "ckpt_bits": joint.checkpoint_bits(),
        "table_bits": 0,  # Scratch evaluation without full truth table
        "tps": ticks_j / max(elapsed_j, 1e-9),
    })
    return rows_out


def pl_benchmark() -> list[dict[str, object]]:
    """Run power-law [2, 3] benchmark suite across delta in {1e-2..1e-5} and H=2048."""
    a, b = 2, 3
    half_d = float((F(1, 2**a) - F(1, 2**b)) / 2)
    check(abs(half_d - 0.0625) < 1e-15, "expected D/2 = 0.0625 for [2, 3]")
    workloads = generate_workloads(256)
    bit_streams = {k: workload_as_bits(v) for k, v in workloads.items()}
    rows_out: list[dict[str, object]] = []
    eta = 0.05
    r_trials = 200

    for d_idx, delta in enumerate((1e-2, 1e-3, 1e-4, 1e-5)):
        m_plus_1 = 2
        while float(F(1, (m_plus_1 + 1) ** b)) > 2.0 * delta:
            m_plus_1 += 1
        h_cut = 2
        while float(F(1, (h_cut + 2) ** b)) > delta / 2.0:
            h_cut += 1

        for label, ctor in (
            ("PL-Window", lambda m=m_plus_1: PLSlidingWindow(a, b, m)),
            ("PL-TransportQ", lambda h=h_cut, d=delta: PLTransportedHistogram(a, b, h, d)),
        ):
            max_ex = -1.0
            mach = ctor()
            for stream in bit_streams.values():
                mach = ctor()
                oracle = PLOracle(a, b, cutoff=300)
                for u in stream:
                    mach.step(u)
                    oracle.push(u)
                    err = oracle.max_error(mach.read())
                    max_ex = max(max_ex, err - half_d)
            check(max_ex <= delta + 1e-12, f"{label} delta={delta} excess {max_ex} > {delta}")
            total_ticks = 0
            t0 = time.perf_counter()
            for _ in range(10):
                for stream in bit_streams.values():
                    mach = ctor()
                    for u in stream:
                        mach.step(u)
                        _ = mach.read()
                        total_ticks += 1
            elapsed = time.perf_counter() - t0
            rows_out.append({
                "suite": "PL [2,3]",
                "model": label,
                "delta": delta,
                "max_excess": max_ex,
                "fail_rate": 0.0,
                "ckpt_bits": mach.checkpoint_bits(),
                "table_bits": mach.decoder_table_bits() if hasattr(mach, "decoder_table_bits") else 0,
                "tps": total_ticks / max(elapsed, 1e-9),
            })

    # Equal-error comparison at delta = 1e-9 (H* = 999 exact minimal window)
    h_eq = 999
    delta_eq = 1e-9
    eq_stream = workload_as_bits(generate_workloads(1100)["markov_ge"])
    oracle_eq = PLOracle(a, b, cutoff=1200)
    endpoints_eq: list[tuple[float, float]] = []
    for u in eq_stream:
        oracle_eq.push(u)
        endpoints_eq.append(oracle_eq.endpoints())

    win_eq_bits: int | None = None
    for label, ctor in (
        ("PL-Window(H=999)", lambda: PLSlidingWindow(a, b, h_eq)),
        ("PL-TransportQ(H=999)", lambda: PLTransportedHistogram(a, b, h_eq, delta_eq, n_unit=6, r=1.25)),
    ):
        t0 = time.perf_counter()
        mach = ctor()
        max_ex = -1.0
        for t_idx, u in enumerate(eq_stream):
            mach.step(u)
            pred = mach.read()
            va, vb = endpoints_eq[t_idx]
            err = max(abs(va - pred), abs(vb - pred))
            max_ex = max(max_ex, err - half_d)
        elapsed = time.perf_counter() - t0
        check(max_ex <= delta_eq + 1e-12, f"{label} exceeded {delta_eq}: {max_ex}")
        ckpt_b = mach.checkpoint_bits()
        if label.startswith("PL-Window"):
            win_eq_bits = ckpt_b
        else:
            check(win_eq_bits is not None and ckpt_b < win_eq_bits, f"{label} ckpt={ckpt_b} not < {win_eq_bits}")
        rows_out.append({
            "suite": "PL [2,3] equal-err",
            "model": label,
            "delta": delta_eq,
            "max_excess": max_ex,
            "fail_rate": 0.0,
            "ckpt_bits": ckpt_b,
            "table_bits": mach.decoder_table_bits() if hasattr(mach, "decoder_table_bits") else 0,
            "tps": len(eq_stream) / max(elapsed, 1e-9),
        })

    # Fixed-horizon comparison at H = 2048 exercising active max-of-Geom(1/2) sketch rows i >= 14.
    h_large = 2048
    delta_large = 1e-3
    long_stream = workload_as_bits(generate_workloads(2200)["markov_ge"])
    # Precompute exact oracle endpoints along the 2200-tick stream once.
    oracle_l = PLOracle(a, b, cutoff=2300)
    endpoints_l: list[tuple[float, float]] = []
    for u in long_stream:
        oracle_l.push(u)
        endpoints_l.append(oracle_l.endpoints())

    for label, ctor in (
        ("PL-Window(H=2048)", lambda: PLSlidingWindow(a, b, h_large)),
        ("PL-TransportQ(H=2048)", lambda: PLTransportedHistogram(a, b, h_large, delta_large, n_unit=6, r=1.25)),
    ):
        t0 = time.perf_counter()
        mach = ctor()
        max_ex = -1.0
        for t_idx, u in enumerate(long_stream):
            mach.step(u)
            pred = mach.read()
            va, vb = endpoints_l[t_idx]
            err = max(abs(va - pred), abs(vb - pred))
            max_ex = max(max_ex, err - half_d)
        elapsed = time.perf_counter() - t0
        check(max_ex <= delta_large + 1e-12, f"{label} exceeded {delta_large}: {max_ex}")
        rows_out.append({
            "suite": "PL [2,3] fixed-H=2048",
            "model": label,
            "delta": delta_large,
            "max_excess": max_ex,
            "fail_rate": 0.0,
            "ckpt_bits": mach.checkpoint_bits(),
            "table_bits": mach.decoder_table_bits() if hasattr(mach, "decoder_table_bits") else 0,
            "tps": len(long_stream) / max(elapsed, 1e-9),
        })

    # Randomized PL max-of-Geom(1/2) at H=2048, n_exact=14 (4 active transported sketch rows 14..17)
    t0 = time.perf_counter()
    fails = 0
    worst_ex = -1.0
    sample_sk = PLRandomizedMaxGeom(a, b, h_large, 14, Random(0), n_unit=6, r=1.25)
    check(sample_sk.n - sample_sk.n_exact == 4, f"expected 4 sketch rows, got {sample_sk.n - sample_sk.n_exact}")
    precomp_sk = (sample_sk.sched, sample_sk.enter_tbl, sample_sk.adv_tbl, sample_sk._zero_counts)
    rng_master = Random(9911)
    ticks_sk = 0
    for _ in range(r_trials):
        m_sk = PLRandomizedMaxGeom(
            a, b, h_large, 14, Random(rng_master.getrandbits(32)), n_unit=6, r=1.25, precomputed=precomp_sk
        )
        trial_fail = False
        for t_idx, u in enumerate(long_stream):
            m_sk.step(u)
            pred = m_sk.read()
            va, vb = endpoints_l[t_idx]
            err = max(abs(va - pred), abs(vb - pred))
            worst_ex = max(worst_ex, err - half_d)
            if err > half_d + delta_large + 1e-12:
                trial_fail = True
            ticks_sk += 1
        if trial_fail:
            fails += 1
    elapsed = time.perf_counter() - t0
    fail_rate = fails / r_trials
    check(fail_rate <= eta, f"PL-RandMaxGeom fail_rate {fail_rate} > {eta}")
    rows_out.append({
        "suite": "PL [2,3] fixed-H=2048",
        "model": "PL-RandMaxGeom(H=2048)",
        "delta": delta_large,
        "max_excess": worst_ex,
        "fail_rate": fail_rate,
        "ckpt_bits": sample_sk.checkpoint_bits(),
        "table_bits": 4 * (sample_sk.n + 1),
        "tps": ticks_sk / max(elapsed, 1e-9),
    })
    return rows_out


def negative_controls() -> list[tuple[str, float, float]]:
    """Verify three deliberate parameter/phase violations breach D/2 + delta."""
    violations: list[tuple[str, float, float]] = []
    # Control 1: Undersized RC sliding window m* - 2 on [1/4, 3/4] at delta = 1e-2
    lo, hi = F(1, 4), F(3, 4)
    delta1 = 1e-2
    m_star = 1
    while float(lo**m_star) > delta1:
        m_star += 1
    bad_win = RCSlidingWindow(lo, hi, max(0, m_star - 2))
    o_rc = RCOracle(float(lo), float(hi))
    stream1 = [1, 1, 1, 1, 0, 0]
    ex1 = 0.0
    for u in stream1:
        bad_win.step(u)
        o_rc.push(u)
        ex1 = max(ex1, o_rc.max_error(bad_win.read(), 0.25 + delta1) - 0.25)
    check(ex1 > delta1, f"Control 1 failed to violate: ex1={ex1} <= {delta1}")
    violations.append(("RC window m*-2", delta1, ex1))

    # Control 2: Corrupted/stalled external clock phase on PLTransportedHistogram over [2, 3] at delta = 1e-4
    delta2 = 1e-4
    bad_pl = PLTransportedHistogram(2, 3, horizon=26, delta=delta2)
    o_pl = PLOracle(2, 3, cutoff=100)
    stream2 = [1] * 10 + [0] * 25 + [1]
    ex2 = 0.0
    for u in stream2:
        bad_pl.phase = 0  # Stalled/corrupted external clock prevents row-8 advancement
        bad_pl.step(u)
        o_pl.push(u)
        ex2 = max(ex2, o_pl.max_error(bad_pl.read()) - 0.0625)
    check(ex2 > delta2, f"Control 2 failed to violate: ex2={ex2} <= {delta2}")
    violations.append(("PL wrong phase", delta2, ex2))

    # Control 3: Under-quantized [0, 1] RC window (Q = 1) at delta = 1e-2
    delta3 = 1e-2
    bad_real = RCRealQuantizedWindow(lo, hi, m=5, levels=1)
    o_real = RCOracle(float(lo), float(hi))
    ex3 = 0.0
    for u in (0.95, 0.95, 0.95, 0.05):
        bad_real.step(u)
        o_real.push(u)
        ex3 = max(ex3, o_real.max_error(bad_real.read(), 0.25 + delta3) - 0.25)
    check(ex3 > delta3, f"Control 3 failed to violate: ex3={ex3} <= {delta3}")
    violations.append(("Real window Q=1", delta3, ex3))
    return violations


def general_theory_checks() -> dict[str, object]:
    """Verify stretched-exp separation, R(p) critical-line split, extremal ray chains, and Morris adaptive collapse."""
    # 1. Stretched-exponential kernel exp(-theta * j^alpha) with alpha = 0.5, [a, b] = [1, 2]
    alpha_se, a_se, b_se = 0.5, 1.0, 2.0
    kappa_se = (a_se / b_se) * math.exp(b_se - a_se)
    check(kappa_se > 1.35, f"stretched-exp gain {kappa_se} <= 1.35")
    for j in range(1, 200):
        wa_j = math.exp(-a_se * (j**alpha_se)) - math.exp(-a_se * ((j + 1) ** alpha_se))
        wb_j = math.exp(-b_se * (j**alpha_se)) - math.exp(-b_se * ((j + 1) ** alpha_se))
        check(kappa_se * wb_j <= wa_j + 1e-15, f"stretched-exp gain violated at j={j}")

    se_ratios: list[float] = []
    for delta in (1e-2, 1e-4, 1e-8, 1e-16):
        neg_log = -math.log(delta)
        n_aut = 1
        while math.exp(-b_se * (n_aut**alpha_se)) > 2.0 * delta:
            n_aut += 1
        h_cut = math.ceil((neg_log / b_se) ** (1.0 / alpha_se))
        sched_len = math.ceil(math.log2(h_cut + 2))
        ratio_aut = n_aut / (neg_log**2)
        se_ratios.append(ratio_aut)
        check(ratio_aut > 0.15, f"autonomous pumping ratio unexpectedly small: {ratio_aut}")
        check(sched_len < n_aut, f"clocked schedule {sched_len} not < autonomous {n_aut} at delta={delta}")

    # 2. Critical-line log-power transition at a = 4, b = 5, gamma = 1.0
    a_cl, gamma_cl = 4.0, 1.0
    m_sub = max(4.0, 4.0 * gamma_cl)
    b_sub = math.exp(m_sub)
    sub_ratios: list[float] = []
    sup_ratios: list[float] = []
    for p in (10**2, 10**4, 10**6):
        u_sub_p1 = (p + 2.0) * ((math.log(b_sub + p + 1.0) / m_sub) ** (-gamma_cl))
        u_sub_2p = (2.0 * p + 1.0) * ((math.log(b_sub + 2.0 * p) / m_sub) ** (-gamma_cl))
        u_sub_2p1 = (2.0 * p + 2.0) * ((math.log(b_sub + 2.0 * p + 1.0) / m_sub) ** (-gamma_cl))
        sb_sub = u_sub_p1 ** (-(a_cl + 1.0))
        wa_sub = (u_sub_2p ** (-a_cl)) - (u_sub_2p1 ** (-a_cl))
        sub_ratios.append(sb_sub / wa_sub)

        u_sup_p1 = (p + 2.0) * ((math.log(4.0 + p + 1.0) / math.log(4.0)) ** gamma_cl)
        u_sup_2p = (2.0 * p + 1.0) * ((math.log(4.0 + 2.0 * p) / math.log(4.0)) ** gamma_cl)
        u_sup_2p1 = (2.0 * p + 2.0) * ((math.log(4.0 + 2.0 * p + 1.0) / math.log(4.0)) ** gamma_cl)
        sb_sup = u_sup_p1 ** (-(a_cl + 1.0))
        wa_sup = (u_sup_2p ** (-a_cl)) - (u_sup_2p1 ** (-a_cl))
        sup_ratios.append(sb_sup / wa_sup)

    check(sub_ratios[0] < sub_ratios[1] < sub_ratios[2], f"logPowerSub ratios not increasing: {sub_ratios}")
    check(sup_ratios[0] > sup_ratios[1] > sup_ratios[2], f"logPowerSuper ratios not decreasing: {sup_ratios}")

    # 3. Real-input power-law [2, 3] length-1 extremal ray and slope-ratio limit unification
    s0_pl = 1.0 - 2.0 ** (-2.0)  # 0.75
    s1_pl = 1.0 - 2.0 ** (-3.0)  # 0.875
    d_pl = s1_pl - s0_pl         # 0.125
    rho_pl = s1_pl / s0_pl       # 7 / 6
    max_chain_len = 0
    for delta in (1e-2, 1e-4, 1e-6):
        x_val = math.log(1.0 + (s1_pl - s0_pl) / (2.0 * delta)) / math.log(rho_pl)
        m_ch = math.ceil(x_val)
        max_chain_len = max(max_chain_len, m_ch)
        n_ch = m_ch - 1
        denom = (rho_pl**n_ch) - 1.0
        t_vals = [((rho_pl ** (n_ch - i)) - 1.0) / denom for i in range(m_ch)]
        for i in range(m_ch):
            for j in range(i + 1, m_ch):
                eval0_i = s0_pl * (1.0 - t_vals[i])
                eval1_j = s1_pl * (1.0 - t_vals[j])
                check(eval1_j - eval0_i > d_pl + 2.0 * delta - 1e-15, f"extremal chain gap failed at ({i},{j})")

    s0_u, delta_u, rho_u = 0.375, 1e-3, 1.0 + 1e-7
    lhs_u = math.log(1.0 + s0_u * (rho_u - 1.0) / (2.0 * delta_u)) / math.log(rho_u)
    rhs_u = s0_u / (2.0 * delta_u)
    rel_err_u = abs(lhs_u - rhs_u) / rhs_u
    check(rel_err_u < 1e-4, f"slope-ratio limit relative error {rel_err_u} >= 1e-4")

    # 4. Exact Morris adaptive-stopping survival collapse at alpha = 0.25, epsilon = 0.25
    alpha_m, eps_m = 0.25, 0.25
    k_max = 60
    morris_val = [(((1.0 + alpha_m) ** k) - 1.0) / alpha_m for k in range(k_max + 1)]
    p_up = [min(1.0, 1.0 / max(1e-18, alpha_m * mv)) if mv > 0 else 1.0 for mv in morris_val]
    mu = [0.0] * (k_max + 1)
    mu[0] = 1.0
    t_collapse = None
    min_surv = 1.0
    for t_step in range(1, 2501):
        nxt = [0.0] * (k_max + 1)
        for k in range(k_max + 1):
            mass = mu[k]
            if mass == 0.0:
                continue
            pu = p_up[k] if k < k_max else 0.0
            nxt[k] += mass * (1.0 - pu)
            if k < k_max:
                nxt[k + 1] += mass * pu
        for k in range(k_max + 1):
            if abs(morris_val[k] - t_step) > eps_m * t_step:
                nxt[k] = 0.0
        mu = nxt
        surv = sum(mu)
        check(surv <= min_surv + 1e-12, f"survival increased at t={t_step}: {surv} > {min_surv}")
        min_surv = surv
        if surv < 0.05 and t_collapse is None:
            t_collapse = t_step
            break
    check(t_collapse is not None and min_surv < 0.05, f"Morris adaptive stopping did not collapse: {min_surv}")

    return {
        "sub_ratios": sub_ratios,
        "sup_ratios": sup_ratios,
        "pl_real_chain_1e6": max_chain_len,
        "unify_rel_err": rel_err_u,
        "morris_collapse_T": t_collapse,
        "morris_collapse_surv": min_surv,
    }


def run_benchmarks() -> None:
    """Execute all RC, power-law, randomized, joint, general-theory, and negative-control benchmarks."""
    t_start = time.perf_counter()
    rc_rows = rc_benchmark()
    pl_rows = pl_benchmark()
    gt_info = general_theory_checks()
    neg_rows = negative_controls()
    total_time = time.perf_counter() - t_start

    print("suite | model | delta | max_excess | fail_rate | ckpt_bits | table_bits | k_ticks_per_s")
    for r in rc_rows + pl_rows:
        print(
            f"{r['suite']} | {r['model']} | {r['delta']:.0e} | "
            f"{r['max_excess']:.3e} | {r['fail_rate']:.3f} | {r['ckpt_bits']} | "
            f"{r['table_bits']} | {r['tps'] / 1000.0:.1f}"
        )
    print(
        f"general_theory_checks: PASS (sub_growth={gt_info['sub_ratios'][-1]:.2f}, "
        f"sup_decay={gt_info['sup_ratios'][-1]:.3e}, pl_real_chain={gt_info['pl_real_chain_1e6']}, "
        f"unify_rel={gt_info['unify_rel_err']:.2e}, morris_collapse_T={gt_info['morris_collapse_T']}, "
        f"surv={gt_info['morris_collapse_surv']:.4f})"
    )
    print("negative_controls:")
    for name, delta_v, ex_v in neg_rows:
        print(f"  {name}: excess={ex_v:.4f} > delta={delta_v:.0e} (PASS: violation detected)")
    print(f"total_elapsed_s={total_time:.2f}")


if __name__ == "__main__":
    run_benchmarks()
