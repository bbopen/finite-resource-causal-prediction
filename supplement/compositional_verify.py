"""Exact finite witnesses for CompositionalNetwork.lean. Python 3.12, standard library."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import math


def check(condition: bool, message: str = "verification check failed") -> None:
    if not condition:
        raise RuntimeError(message)


def solve_linear_exact(mat: list[list[F]], rhs: list[F]) -> list[F]:
    """Exact Gaussian elimination over Q for nonsingular M-matrices."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        check(piv is not None, f"singular matrix at column {col}")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pv
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    sol = [aug[i][n] for i in range(n)]
    for i in range(n):
        lhs = sum(mat[i][j] * sol[j] for j in range(n))
        check(lhs == rhs[i], f"linear solve residual mismatch at row {i}")
    return sol


def verify_off_support_residual() -> None:
    """A zero direct coefficient can leave a nonzero residual contribution."""
    coupling = F(1, 10)
    system = [[F(1), -coupling], [F(0), F(1)]]
    target = adjoint = [F(1), F(0)]
    residual = [target[j] - sum(adjoint[i] * system[i][j] for i in range(2))
                for j in range(2)]
    check(residual == [0, coupling])
    for amplitude in (F(0), F(1)):
        source = [F(0), amplitude]
        error = solve_linear_exact(system, source)
        check(max(error) <= 1)
        check(sum(v * b for v, b in zip(adjoint, source)) == 0)
        check(error[0] == sum(r * e for r, e in zip(residual, error)) == coupling * amplitude)


def verify_adjoint_network() -> dict[str, object]:
    """Verify sparse positive-adjoint bounds on an 8x8 screened thermal grid (n=64)."""
    side = 8
    n = side * side

    def idx(r: int, c: int) -> int:
        return r * side + c

    # Scenario A: connected heterogeneous 8x8 screened thermal lattice.
    gamma_conn = [[F(0) for _ in range(n)] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            i = idx(r, c)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < side and 0 <= nc < side:
                    # Heterogeneous strictly positive couplings summing to <= 1/3 < 1.
                    w = F(1, 14) if (r + c) % 2 == 0 else F(1, 16)
                    if r < 4 and c < 4:
                        w = F(1, 12)
                    gamma_conn[i][idx(nr, nc)] = w

    row_sums = [sum(gamma_conn[i]) for i in range(n)]
    rho = max(row_sums)
    check(rho == F(1, 3), f"expected max row sum 1/3, got {rho}")

    # Solve (I - Gamma^T) v = e_{i_*} at center site (3, 3).
    target = idx(3, 3)
    mat_vt = [[(F(1) if i == j else F(0)) - gamma_conn[j][i] for j in range(n)] for i in range(n)]
    rhs_e = [F(1) if i == target else F(0) for i in range(n)]
    v = solve_linear_exact(mat_vt, rhs_e)
    check(all(vj >= 0 for vj in v), "adjoint weights must be nonnegative")
    sum_v = sum(v)
    uniform_amplification = F(1) / (F(1) - rho)
    check(sum_v < uniform_amplification, f"expected sum_v < {uniform_amplification}, got {sum_v}")

    # Verify exact worst-case error identity e[target] == <v, b> for heterogeneous slack b.
    eps = F(1, 1000)
    b_het = [eps / (n * v[j]) if v[j] > 0 else eps for j in range(n)]
    mat_fwd = [[(F(1) if i == j else F(0)) - gamma_conn[i][j] for j in range(n)] for i in range(n)]
    e_exact = solve_linear_exact(mat_fwd, b_het)
    v_dot_b = sum(v[j] * b_het[j] for j in range(n))
    check(e_exact[target] == v_dot_b == eps, f"heterogeneous adjoint equality failed: {e_exact[target]}")

    # Uniform local slack permitted by adjoint sum vs uniform row-sum bound.
    uniform_tol_adjoint = eps / sum_v
    uniform_tol_worst = eps * (F(1) - rho)
    check(uniform_tol_adjoint > uniform_tol_worst, "adjoint tolerance should exceed uniform bound")

    # Scenario B: screened decoupled 4x4 active component S inside the 64-site network.
    gamma_dec = [[F(0) for _ in range(n)] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            i = idx(r, c)
            in_s = (r < 4 and c < 4)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < side and 0 <= nc < side:
                    nbr_in_s = (nr < 4 and nc < 4)
                    # S cannot depend on sites outside S, modeling decoupled upstream sector.
                    if in_s and not nbr_in_s:
                        continue
                    gamma_dec[i][idx(nr, nc)] = F(1, 12) if in_s else F(1, 16)

    mat_vt_dec = [[(F(1) if i == j else F(0)) - gamma_dec[j][i] for j in range(n)] for i in range(n)]
    v_dec = solve_linear_exact(mat_vt_dec, rhs_e)
    supp_v = {j for j, vj in enumerate(v_dec) if vj > 0}
    expected_supp = {idx(r, c) for r in range(4) for c in range(4)}
    check(supp_v == expected_supp, f"active support mismatch: len={len(supp_v)}")

    # Assign huge errors (delta = 1/2) outside S and tight slack inside S: target stays <= eps.
    b_active = [eps / (len(supp_v) * v_dec[j]) if j in supp_v else F(1, 2) for j in range(n)]
    mat_fwd_dec = [[(F(1) if i == j else F(0)) - gamma_dec[i][j] for j in range(n)] for i in range(n)]
    e_dec = solve_linear_exact(mat_fwd_dec, b_active)
    check(e_dec[target] == eps, f"active-support allocation failed: {e_dec[target]} != {eps}")

    # Negative control: exceed target local slack by +1/10000 and verify target error > eps.
    b_bad = b_active[:]
    b_bad[target] += F(1, 10000)
    e_bad = solve_linear_exact(mat_fwd_dec, b_bad)
    check(e_bad[target] > eps, f"negative control failed: {e_bad[target]} <= {eps}")

    return {
        "sum_v_conn": sum_v,
        "uniform_amp": uniform_amplification,
        "tol_gain": float(uniform_tol_adjoint / uniform_tol_worst),
        "active_count": len(supp_v),
        "neg_control_target_err": e_bad[target],
    }


def _power_shifted_schedule(r: float, cap: int, n_unit: int, horizon: int) -> tuple[int, list[int]]:
    """Standalone reconstruction of PowerLaw.shifted interval widths."""
    period = 1 << cap
    w: list[int] = []
    cur = 0
    while cur < horizon or not w:
        idx = len(w)
        wi = 1 if idx < n_unit else (1 << min(cap, math.ceil(r ** (idx - n_unit))))
        w.append(wi)
        cur += wi
    return period, w


def _ceil_log2(n: int) -> int:
    return 0 if n <= 1 else (n - 1).bit_length()


def verify_shared_table_amortization() -> list[tuple[int, int, int, int, int]]:
    """Verify exact N>=2 breakeven for PL [2,3] H=999, delta=1e-9."""
    horizon = 999
    delta = 1e-9
    cap = horizon.bit_length()
    period, w = _power_shifted_schedule(1.25, cap, 6, horizon)
    n_rows = len(w)
    check(period == 1024, f"expected period 1024, got {period}")
    check(n_rows == 17, f"expected 17 schedule rows, got {n_rows}")

    ckpt_bits = 1 + sum(4 * _ceil_log2(2 * wi + 1) for wi in w)
    p_bits = max(8, math.ceil(math.log2(max(1.0, 4.0 * horizon / delta))) + 1)
    table_bits = (n_rows + 1) * (p_bits + 1)
    clock_bits = _ceil_log2(period)
    window_table_matched = (horizon - 1) * (p_bits + 1)

    check(ckpt_bits == 325, f"expected ckpt_bits=325, got {ckpt_bits}")
    check(table_bits == 792, f"expected table_bits=792, got {table_bits}")
    check(clock_bits == 10, f"expected clock_bits=10, got {clock_bits}")
    check(window_table_matched == 43912, f"expected matched window table 43912, got {window_table_matched}")

    # Single-component vs multi-component shared-table breakeven.
    check(table_bits + ckpt_bits > horizon, "N=1 shared+ckpt must exceed 999 on-the-fly window")
    check(table_bits + 2 * ckpt_bits < 2 * horizon, "N=2 breakeven failed")
    check(table_bits + clock_bits + 2 * ckpt_bits < 2 * horizon, "N=2 breakeven with clock failed")

    rows = []
    for count in (1, 2, 10, 100, 1000):
        tot_shared = table_bits + count * ckpt_bits
        tot_shared_with_clk = table_bits + clock_bits + count * ckpt_bits
        tot_win_onthefly = count * horizon
        tot_win_tab = window_table_matched + count * horizon
        if count >= 2:
            check(tot_shared < tot_win_onthefly, f"amortized shared failed at N={count}")
            check(tot_shared_with_clk < tot_win_onthefly, f"amortized shared+clk failed at N={count}")
        rows.append((count, tot_shared, tot_shared_with_clk, tot_win_onthefly, tot_win_tab))
    return rows


def _tail_weights(tail: list[F]) -> list[F]:
    return [tail[j] - tail[j + 1] for j in range(len(tail) - 1)]


def _conv_tail(tail_u: list[F], tail_v: list[F], max_m: int) -> list[F]:
    wu = _tail_weights(tail_u)
    wv = _tail_weights(tail_v)
    out = []
    cum = F(0)
    for m in range(max_m + 1):
        out.append(F(1) - cum)
        if m < max_m:
            cm = sum(wu[i] * wv[m - i] for i in range(m + 1))
            cum += cm
    return out


def verify_cascade_convolution() -> dict[str, F]:
    """Verify exact rational convTail identities and universal tail sandwich up to m=200."""
    max_m = 200
    tail_pl2 = [F(1, (j + 1) ** 2) for j in range(max_m + 2)]
    tail_rc_q = [F(1, 4) ** j for j in range(max_m + 2)]

    # 1. PL(2) * PL(2) tail invariance.
    pl_pl = _conv_tail(tail_pl2, tail_pl2, max_m)
    for m in range(max_m + 1):
        low = max(tail_pl2[m], tail_pl2[m])
        high = tail_pl2[m // 2] + tail_pl2[m - m // 2]
        check(low <= pl_pl[m] <= high, f"PL(2)*PL(2) sandwich failed at m={m}")
        check(pl_pl[m] <= 8 * tail_pl2[m], f"PL(2)*PL(2) invariance constant 2^(2+1)=8 failed at m={m}")

    # 2. RC(1/4) * PL(2) heavy-tail dominance.
    rc_pl = _conv_tail(tail_rc_q, tail_pl2, max_m)
    rc_pl_rev = _conv_tail(tail_pl2, tail_rc_q, max_m)
    for m in range(max_m + 1):
        check(rc_pl[m] == rc_pl_rev[m], f"commutativity failed at m={m}")
        low = max(tail_rc_q[m], tail_pl2[m])
        high = tail_rc_q[m // 2] + tail_pl2[m - m // 2]
        check(low <= rc_pl[m] <= high, f"RC*PL sandwich failed at m={m}")
        # Verify exact tail identity convTail_exact.
        w_rc = _tail_weights(tail_rc_q)
        exact_rhs = tail_rc_q[m] + sum(w_rc[i] * tail_pl2[m - i] for i in range(m))
        check(rc_pl[m] == exact_rhs, f"convTail_exact mismatch at m={m}")

    # 3. RC(1/8) * RC(r) exact formula comparison for r in {1/4, 5/16, 3/8}.
    a0 = F(1, 8)
    tail_a0 = [a0 ** j for j in range(max_m + 2)]
    max_rc_ratio = F(0)
    for r in (F(1, 4), F(5, 16), F(3, 8)):
        tail_r = [r ** j for j in range(max_m + 2)]
        casc = _conv_tail(tail_a0, tail_r, max_m)
        for m in range(max_m + 1):
            closed = ((F(1) - a0) * (r ** (m + 1)) - (F(1) - r) * (a0 ** (m + 1))) / (r - a0)
            check(casc[m] == closed, f"RC cascade closed form mismatch at r={r}, m={m}")
            low = max(tail_a0[m], tail_r[m])
            high = tail_a0[m // 2] + tail_r[m - m // 2]
            check(low <= casc[m] <= high, f"RC*RC sandwich failed at r={r}, m={m}")
        max_rc_ratio = max(max_rc_ratio, casc[10] / tail_r[10])

    return {
        "pl_pl_ratio_200": pl_pl[200] / tail_pl2[200],
        "rc_pl_ratio_200": rc_pl[200] / tail_pl2[200],
        "rc_rc_ratio_10": max_rc_ratio,
    }


def _rpow_dec(base: Decimal, exp: Decimal) -> Decimal:
    # Exact high-precision Decimal evaluation for half-integer exponents.
    twice = int(exp * Decimal(2))
    check(Decimal(twice) == exp * Decimal(2), f"unsupported non-half-integer exponent {exp}")
    abs_twice = abs(twice)
    sq_part = base ** (abs_twice // 2)
    res = sq_part * (base.sqrt() if abs_twice % 2 == 1 else Decimal(1))
    return Decimal(1) / res if twice < 0 else res


def verify_diffusive_lattice() -> list[tuple[Decimal, Decimal, Decimal, float, float]]:
    """Verify diffusiveFamily single-crossing, R(p) <= C/(p+1), and clocked lower constant."""
    cases = [
        (Decimal("0.5"), Decimal("2"), Decimal("4")),
        (Decimal("1"), Decimal("1"), Decimal("2")),
        (Decimal("1.5"), Decimal("1"), Decimal("2")),
    ]
    out = []
    with localcontext() as ctx:
        ctx.prec = 60
        for alpha, a, b in cases:
            check(alpha * a >= Decimal(1), "condition 1 <= alpha * a failed")

            def S(theta: Decimal, j: int) -> Decimal:
                return _rpow_dec(Decimal(1) + theta * Decimal(j), -alpha)

            def w(theta: Decimal, j: int) -> Decimal:
                return S(theta, j) - S(theta, j + 1)

            check(w(a, 0) < w(b, 0), f"initial ordering w_a(0) < w_b(0) failed at alpha={alpha}")
            max_scaled_rp = Decimal(0)
            c_bound = alpha * max(Decimal(1), a) * _rpow_dec(b / a, alpha)
            for j in range(1, 501):
                wa, wb = w(a, j), w(b, j)
                check(wa > wb, f"crossing monotonicity w_a({j}) > w_b({j}) failed at alpha={alpha}")
                rp = wa / S(b, j)
                check(rp * Decimal(j + 1) <= c_bound + Decimal("1e-45"), f"R(p) upper failed at j={j}")
                max_scaled_rp = max(max_scaled_rp, rp * Decimal(j + 1))

            # Evaluate Lean lower-bound constant (c_lo / (16 * C_hi)) * (c_lo / 12)^(1/alpha).
            c1 = Decimal(1) + Decimal(3) * b
            c_lo = alpha * b * _rpow_dec(c1, -alpha - Decimal(1))
            c_hi = alpha * a * _rpow_dec(a, -alpha - Decimal(1))
            prefactor = float(c_lo / (Decimal(16) * c_hi)) * (float(c_lo / Decimal(12)) ** (1.0 / float(alpha)))
            out.append((alpha, a, b, float(max_scaled_rp), prefactor))
    return out


def verify_rc_cascade_and_tied_peak() -> dict[str, object]:
    """Verify 2-stage RC cascade wrapping excess and [1/4, 3/4] tied-peak separation."""
    a0, l, h = F(1, 8), F(1, 4), F(3, 8)
    check(2 * h + a0 <= 1, "capacity hypothesis 2h + a0 <= 1 failed")

    # Closed-form cascade tail peak at j = 1 (since l + h <= 1).
    def S_cas(r: F, j: int) -> F:
        return ((F(1) - a0) * (r ** (j + 1)) - (F(1) - r) * (a0 ** (j + 1))) / (r - a0)

    diam_exact = S_cas(h, 1) - S_cas(l, 1)
    check(diam_exact == (F(1) - a0) * (h - l) == F(7, 64), f"D_cas mismatch: {diam_exact}")
    for j in range(0, 50):
        check(S_cas(h, j) - S_cas(l, j) <= diam_exact, f"j={j} exceeded j=1 peak")

    modular_diam = h - l
    wrapping_excess = modular_diam - diam_exact
    check(wrapping_excess == a0 * (h - l) == F(1, 64), f"wrapping excess mismatch: {wrapping_excess}")

    # Numerical separations at delta in {1e-3, 1e-6, 1e-9} for [1/4, 3/4] tied peak (k=1).
    l2, h2 = F(1, 4), F(3, 4)
    check(h2 - l2 == h2 ** 2 - l2 ** 2 == F(1, 2), "tied-peak condition failed at [1/4, 3/4]")
    eta = 0.05
    tied_rows = []
    for delta in (1e-3, 1e-6, 1e-9):
        m_del = max(1, math.ceil(-math.log(delta)))
        l_del = m_del.bit_length()  # floor(log2(M))+1 matches Nat.log2 + 1
        k_mod_18 = (1.0 - eta) * math.log(1.0 + float(h - l) / (2.0 * delta)) / math.log(float((1 - l) / (1 - h)))
        k_mod_tied = (1.0 - eta) * float((F(1) - l2) * l2) / (2.0 * delta)
        tied_rows.append((delta, l_del, k_mod_18, k_mod_tied))

    return {
        "diam_cas": diam_exact,
        "modular_diam": modular_diam,
        "wrapping_excess": wrapping_excess,
        "tied_rows": tied_rows,
    }


def main() -> None:
    verify_off_support_residual()
    adj = verify_adjoint_network()
    amort = verify_shared_table_amortization()
    conv = verify_cascade_convolution()
    diff = verify_diffusive_lattice()
    cas = verify_rc_cascade_and_tied_peak()

    print(
        f"[1] Adjoint 8x8 network (n=64): sum_v={float(adj['sum_v_conn']):.6f} < "
        f"1/(1-rho)={float(adj['uniform_amp']):.2f} (tol_gain={adj['tol_gain']:.3f}x); "
        f"active_support={adj['active_count']}/64; neg_ctrl_err={float(adj['neg_control_target_err']):.6f} > 0.001"
    )
    print("[2] Shared-table amortization (PL [2,3], H=999, delta=1e-9):")
    for count, tot_s, tot_sc, tot_w, tot_wt in amort:
        print(
            f"    N={count:4d}: TransportQ(shared_tbl=792)={tot_s:7d} (with 10b clk={tot_sc:7d}) | "
            f"Window(0-tbl)={tot_w:7d} | Window(44b-tbl)={tot_wt:7d}"
        )
    print(
        f"[3] Cascade convTail (m<=200): PL(2)*PL(2) ratio@200={float(conv['pl_pl_ratio_200']):.4f} <= 8; "
        f"RC(1/4)*PL(2) ratio@200={float(conv['rc_pl_ratio_200']):.4f}; "
        f"RC(1/8)*RC(r) max_ratio@10={float(conv['rc_rc_ratio_10']):.4f}"
    )
    print("[4] Diffusive lattice S_theta(j) = (1 + theta*j)^(-alpha), j<=500:")
    for alpha, a, b, max_srp, pref in diff:
        print(f"    alpha={alpha} [a={a}, b={b}]: sup_j (j+1)*R(j)={max_srp:.4f}, clocked_prefactor={pref:.4e}")
    print(
        f"[5] RC(1/8)*RC([1/4,3/8]): D_cas={cas['diam_cas']}, modular={cas['modular_diam']}, "
        f"wrapping_excess={cas['wrapping_excess']}; tied-peak [1/4,3/4] (eta=0.05):"
    )
    for delta, l_del, k_mod_18, k_mod_tied in cas["tied_rows"]:
        print(
            f"    delta={delta:.0e}: L(delta)={l_del:2d} | modular_[1/4,3/8]={k_mod_18:6.1f} | "
            f"tied_[1/4,3/4]={k_mod_tied:14.4f}"
        )


if __name__ == "__main__":
    main()
