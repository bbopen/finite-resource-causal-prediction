#pragma once

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

// Note: Compile translation units including this header with:
//   -frounding-math -fno-fast-math -fno-associative-math -ffp-contract=off
// so dynamic fesetround(FE_UPWARD / FE_DOWNWARD) is strictly respected.

namespace heat3d {

struct ExactInterval {
    double lo;
    double hi;
};

struct ScaledInterval {
    double lo;
    double hi;
    int exp2;
};

struct RoundingGuard {
    int prev;
    explicit RoundingGuard(int mode) : prev(std::fegetround()) {
        if (std::fesetround(mode) != 0) {
            throw std::runtime_error("fesetround failed");
        }
    }
    ~RoundingGuard() { std::fesetround(prev); }
    RoundingGuard(const RoundingGuard&) = delete;
    RoundingGuard& operator=(const RoundingGuard&) = delete;
};

// No-inline directed-rounding primitives so the optimizer never constant-folds
// across fesetround boundaries.
__attribute__((noinline)) inline double add_ru(double a, double b) {
    volatile double va = a, vb = b;
    return va + vb;
}
__attribute__((noinline)) inline double add_rd(double a, double b) {
    volatile double va = a, vb = b;
    return va + vb;
}
__attribute__((noinline)) inline double sub_ru(double a, double b) {
    volatile double va = a, vb = b;
    return va - vb;
}
__attribute__((noinline)) inline double sub_rd(double a, double b) {
    volatile double va = a, vb = b;
    return va - vb;
}
__attribute__((noinline)) inline double mul_ru(double a, double b) {
    volatile double va = a, vb = b;
    return va * vb;
}
__attribute__((noinline)) inline double mul_rd(double a, double b) {
    volatile double va = a, vb = b;
    return va * vb;
}
__attribute__((noinline)) inline double div_ru(double a, double b) {
    volatile double va = a, vb = b;
    return va / vb;
}
__attribute__((noinline)) inline double div_rd(double a, double b) {
    volatile double va = a, vb = b;
    return va / vb;
}

inline void verify_hardware_directed_rounding() {
    volatile double one = 1.0;
    volatile double eps = 1e-17;
    {
        RoundingGuard g(FE_UPWARD);
        volatile double up = one + eps;
        if (!(up > 1.0)) {
            throw std::runtime_error("FE_UPWARD hardware rounding self-check failed");
        }
    }
    {
        RoundingGuard g(FE_DOWNWARD);
        volatile double dn = one - eps;
        if (!(dn < 1.0)) {
            throw std::runtime_error("FE_DOWNWARD hardware rounding self-check failed");
        }
    }
}

inline void normalize_scaled(ScaledInterval& s) {
    if (s.lo == 0.0 && s.hi == 0.0) {
        s.exp2 = 0;
        return;
    }
    int e_hi = 0;
    double m_hi = std::frexp(s.hi, &e_hi);
    if (e_hi != 0) {
        s.lo = std::ldexp(s.lo, -e_hi);
        s.hi = m_hi;
        s.exp2 += e_hi;
    }
}

inline ScaledInterval mul_scaled_exact(const ScaledInterval& a, const ScaledInterval& b) {
    double lo = 0.0, hi = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        lo = mul_rd(a.lo, b.lo);
    }
    {
        RoundingGuard g(FE_UPWARD);
        hi = mul_ru(a.hi, b.hi);
    }
    ScaledInterval out{lo, hi, a.exp2 + b.exp2};
    normalize_scaled(out);
    return out;
}

// Sound enclosure of exp(-r) for 0 <= r <= 0.5 without calling libm exp.
// Alternating series partial sums S_{2M+1}(r) <= exp(-r) <= S_{2M}(r).
inline ExactInterval exp_neg_small_interval(double r) {
    if (r == 0.0) return {1.0, 1.0};
    constexpr int M = 13; // highest term index 2M = 26, r^26/26! <= 3.7e-35
    double t_lo[2 * M + 1];
    double t_hi[2 * M + 1];
    t_lo[0] = 1.0;
    t_hi[0] = 1.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        for (int k = 1; k <= 2 * M; ++k) {
            t_lo[k] = div_rd(mul_rd(t_lo[k - 1], r), static_cast<double>(k));
        }
    }
    {
        RoundingGuard g(FE_UPWARD);
        for (int k = 1; k <= 2 * M; ++k) {
            t_hi[k] = div_ru(mul_ru(t_hi[k - 1], r), static_cast<double>(k));
        }
    }
    double sum_even_lo = 0.0, sum_odd_lo = 0.0;
    double sum_even_hi = 0.0, sum_odd_hi = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        for (int j = 0; j <= M; ++j) sum_even_lo = add_rd(sum_even_lo, t_lo[2 * j]);
        for (int j = 0; j < M; ++j) sum_odd_lo = add_rd(sum_odd_lo, t_lo[2 * j + 1]);
    }
    {
        RoundingGuard g(FE_UPWARD);
        for (int j = 0; j <= M; ++j) sum_even_hi = add_ru(sum_even_hi, t_hi[2 * j]);
        for (int j = 0; j < M; ++j) sum_odd_hi = add_ru(sum_odd_hi, t_hi[2 * j + 1]);
    }
    // Lower bound: S_{2M-1} = (sum_even - t_{2M}) - sum_odd
    double lo = 0.0, hi = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        double even_m1_lo = sub_rd(sum_even_lo, t_hi[2 * M]);
        lo = sub_rd(even_m1_lo, sum_odd_hi);
        if (lo < 0.0) lo = 0.0;
    }
    {
        RoundingGuard g(FE_UPWARD);
        hi = sub_ru(sum_even_hi, sum_odd_lo);
    }
    return {lo, hi};
}

// Sound scaled enclosure [lo, hi] * 2^{exp2} of exp(-u) for any u >= 0 (no libm exp).
inline ScaledInterval exp_neg_scaled(double u) {
    if (u == 0.0) return {0.5, 0.5, 1}; // 0.5 * 2^1 = 1
    // u = half_steps * 0.5 + r with exact IEEE-754 2*u when u < 2^50
    uint64_t half_steps = static_cast<uint64_t>(std::floor(2.0 * u));
    double r = u - 0.5 * static_cast<double>(half_steps);
    ExactInterval e_r = exp_neg_small_interval(r);
    ExactInterval e_half = exp_neg_small_interval(0.5);

    ScaledInterval base{e_half.lo, e_half.hi, 0};
    normalize_scaled(base);
    ScaledInterval pow_half{0.5, 0.5, 1}; // 1.0
    uint64_t e = half_steps;
    while (e > 0) {
        if (e & 1ULL) {
            pow_half = mul_scaled_exact(pow_half, base);
        }
        e >>= 1ULL;
        if (e > 0) {
            base = mul_scaled_exact(base, base);
        }
    }
    ScaledInterval rem{e_r.lo, e_r.hi, 0};
    normalize_scaled(rem);
    return mul_scaled_exact(pow_half, rem);
}

inline double scaled_to_lo_double(const ScaledInterval& s) {
    if (s.lo <= 0.0) return 0.0;
    RoundingGuard g(FE_DOWNWARD);
    // std::ldexp returns exact value if in normal range; underflow shifts downward toward 0
    return std::ldexp(s.lo, s.exp2);
}

inline double scaled_to_hi_double(const ScaledInterval& s) {
    if (s.hi <= 0.0) return 0.0;
    RoundingGuard g(FE_UPWARD);
    double v = std::ldexp(s.hi, s.exp2);
    // Guard extreme underflow against flushing nonzero positive upper bound to 0
    if (v == 0.0) return std::numeric_limits<double>::denorm_min();
    return v;
}

// Computes sound directed-rounded Poisson weights pw_lo[k] <= e^{-u} u^k / k! <= pw_hi[k]
// for k = 0..K, plus tail_hi >= 1 - sum_{k=0}^K p_k(u).
struct PoissonBounds {
    std::vector<double> lo;
    std::vector<double> hi;
    double tail_hi;
};

inline PoissonBounds compute_poisson_bounds(double u, int K) {
    PoissonBounds res;
    res.lo.assign(K + 1, 0.0);
    res.hi.assign(K + 1, 0.0);
    if (u == 0.0) {
        res.lo[0] = 1.0;
        res.hi[0] = 1.0;
        res.tail_hi = 0.0;
        return res;
    }
    int m0 = std::min(K, static_cast<int>(std::floor(u)));
    // Compute scaled p_{m0}(u) = exp(-u) * prod_{j=1}^{m0} (u / j) safely without overflow/underflow
    ScaledInterval cur = exp_neg_scaled(u);
    for (int j = 1; j <= m0; ++j) {
        double q_lo = 0.0, q_hi = 0.0;
        {
            RoundingGuard g(FE_DOWNWARD);
            q_lo = div_rd(u, static_cast<double>(j));
        }
        {
            RoundingGuard g(FE_UPWARD);
            q_hi = div_ru(u, static_cast<double>(j));
        }
        ScaledInterval factor{q_lo, q_hi, 0};
        normalize_scaled(factor);
        cur = mul_scaled_exact(cur, factor);
    }

    // Store scaled intervals for k = 0..K so sequential multiplication never hits subnormal drift
    std::vector<ScaledInterval> sval(K + 1);
    sval[m0] = cur;
    for (int k = m0; k >= 1; --k) {
        double q_lo = 0.0, q_hi = 0.0;
        {
            RoundingGuard g(FE_DOWNWARD);
            q_lo = div_rd(static_cast<double>(k), u);
        }
        {
            RoundingGuard g(FE_UPWARD);
            q_hi = div_ru(static_cast<double>(k), u);
        }
        ScaledInterval fac{q_lo, q_hi, 0};
        normalize_scaled(fac);
        sval[k - 1] = mul_scaled_exact(sval[k], fac);
    }
    for (int k = m0; k < K; ++k) {
        double q_lo = 0.0, q_hi = 0.0;
        {
            RoundingGuard g(FE_DOWNWARD);
            q_lo = div_rd(u, static_cast<double>(k + 1));
        }
        {
            RoundingGuard g(FE_UPWARD);
            q_hi = div_ru(u, static_cast<double>(k + 1));
        }
        ScaledInterval fac{q_lo, q_hi, 0};
        normalize_scaled(fac);
        sval[k + 1] = mul_scaled_exact(sval[k], fac);
    }

    double sum_lo = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        for (int k = 0; k <= K; ++k) {
            res.lo[k] = std::ldexp(sval[k].lo, sval[k].exp2);
            sum_lo = add_rd(sum_lo, res.lo[k]);
        }
    }
    {
        RoundingGuard g(FE_UPWARD);
        for (int k = 0; k <= K; ++k) {
            double v = std::ldexp(sval[k].hi, sval[k].exp2);
            res.hi[k] = (v == 0.0 && sval[k].hi > 0.0) ? std::numeric_limits<double>::denorm_min() : v;
        }
        double t = sub_ru(1.0, sum_lo);
        res.tail_hi = (t < 0.0) ? 0.0 : t;
    }
    return res;
}

// Computes sound upper bounds pk_peak_hi[k] >= e^{-k} * k^k / k! for k = 0..K.
inline std::vector<double> compute_poisson_peak_hi(int K) {
    std::vector<double> out(K + 1, 0.0);
    out[0] = 1.0;
    // Notice p_{k+1}(k+1) / p_k(k) = e^{-1} * ((k+1)/k)^k -> compute directly cleanly!
    ScaledInterval e_m1 = exp_neg_scaled(1.0); // [lo, hi] for e^{-1}
    ScaledInterval cur{0.5, 0.5, 1}; // 1.0
    for (int k = 0; k < K; ++k) {
        // cur tracks p_k(k) = exp(-k) * k^k / k!
        if (k == 0) {
            cur = e_m1; // p_1(1) = e^{-1}
        } else {
            // ratio = e^{-1} * ((k+1)/k)^k
            double r_hi = 0.0, r_lo = 0.0;
            {
                RoundingGuard g(FE_UPWARD);
                r_hi = div_ru(static_cast<double>(k + 1), static_cast<double>(k));
            }
            {
                RoundingGuard g(FE_DOWNWARD);
                r_lo = div_rd(static_cast<double>(k + 1), static_cast<double>(k));
            }
            // Binary exponentiate [r_lo, r_hi]^k
            ScaledInterval base{r_lo, r_hi, 0};
            normalize_scaled(base);
            ScaledInterval pow_r{0.5, 0.5, 1};
            int e = k;
            while (e > 0) {
                if (e & 1) pow_r = mul_scaled_exact(pow_r, base);
                e >>= 1;
                if (e > 0) base = mul_scaled_exact(base, base);
            }
            cur = mul_scaled_exact(cur, mul_scaled_exact(e_m1, pow_r));
        }
        out[k + 1] = scaled_to_hi_double(cur);
    }
    return out;
}

struct CSRMatrix {
    std::string name;
    int m = 0;
    int N = 0;
    int nnz = 0;
    int xc = 0;
    double mu = 0.0;
    double M0 = 1.1;
    double T_final = 40.0;
    double ref_Tmax = 0.0;
    double spec_delta = 1e-4;
    double macro_h = 0.5;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val_lo;
    std::vector<double> val_hi;
    std::vector<double> x0_lo;
    std::vector<double> x0_hi;
};

struct BenchmarkSpec {
    std::string name;
    int m;
    double ref_Tmax;
    double macro_h;
    bool hetero;
};

inline std::vector<BenchmarkSpec> all_benchmark_specs() {
    return {
        {"HEAT01",    5, 0.10369, 2.0, false},
        {"HEAT02",   10, 0.02966, 2.0, false},
        {"HEAT03",   20, 0.01716, 1.0, false},
        {"HEAT04",   50, 0.01161, 1.0, false},
        {"HEAT05",  100, 0.01005, 0.5, false},
        {"HETERO100", 100, 0.0,   0.5, true},
    };
}

inline CSRMatrix build_heat3d_csr(const BenchmarkSpec& spec) {
    const int m = spec.m;
    if (m != 5 && (m < 10 || m % 10 != 0)) {
        throw std::runtime_error("unsupported grid size m");
    }
    const int N = m * m * m;
    const uint64_t mp1 = static_cast<uint64_t>(m + 1);
    const uint64_t mp1_sq = mp1 * mp1;

    // Official exact rational generator parameters:
    //   a = (m + 1)^2 / 100
    //   rob = (m + 1)^2 / (100 * (2m + 3)) = (m + 1)^2 / (100 * (2*(m+1) + 1))
    // Scale all matrix entries by rational scale_den so every edge/cooling term is an exact integer!
    const uint64_t scale_den = spec.hetero ? (1000ULL * (2ULL * mp1 + 1ULL)) : (100ULL * (2ULL * mp1 + 1ULL));
    const uint64_t a_unit = mp1_sq * (spec.hetero ? 10ULL : 1ULL) * (2ULL * mp1 + 1ULL); // a * scale_den
    const uint64_t rob_num = mp1_sq * (spec.hetero ? 10ULL : 1ULL); // rob * scale_den

    auto idx3 = [m](int x, int y, int z) -> int {
        return x + y * m + z * m * m;
    };

    // Edge weight in multiples of (a_unit / 10) for hetero or a_unit for official
    auto edge_num = [&](int x1, int y1, int z1, int x2, int y2, int z2) -> uint64_t {
        if (!spec.hetero) return a_unit;
        // Symmetrized positive conductivity heterogeneity + low-conductivity thermal barrier slab
        int xm = std::min(x1, x2), ym = std::min(y1, y2), zm = std::min(z1, z2);
        uint64_t h = static_cast<uint64_t>(xm * 7 + ym * 13 + zm * 19);
        int factor10 = 5 + static_cast<int>(h % 11ULL); // in [5, 15] -> 0.5x..1.5x
        // Low-conductivity thermal barrier slab across x in [45, 50], y >= 30 (0.25x -> factor / 4 via * 10? use integers: factor in [2..15])
        if (xm >= (m * 9) / 20 && xm <= m / 2 && ym >= (m * 3) / 10) {
            factor10 = 3; // 0.3x conductivity slab
        }
        return (a_unit / 10ULL) * static_cast<uint64_t>(factor10);
    };

    // First compute exact max exit rate diag_num_max to choose integer uniformization rate mu
    uint64_t max_exit_num = 0;
    for (int z = 0; z < m; ++z) {
        for (int y = 0; y < m; ++y) {
            for (int x = 0; x < m; ++x) {
                uint64_t d = 0;
                if (x > 0) d += edge_num(x, y, z, x - 1, y, z);
                if (x + 1 < m) d += edge_num(x, y, z, x + 1, y, z);
                if (y > 0) d += edge_num(x, y, z, x, y - 1, z);
                if (y + 1 < m) d += edge_num(x, y, z, x, y + 1, z);
                if (z > 0) d += edge_num(x, y, z, x, y, z - 1);
                if (z + 1 < m) d += edge_num(x, y, z, x, y, z + 1);
                if (x == m - 1) d += rob_num;
                if (spec.hetero && y == m - 1) d += 2ULL * rob_num;
                if (d > max_exit_num) max_exit_num = d;
            }
        }
    }
    const uint64_t mu_int = (max_exit_num + scale_den - 1ULL) / scale_den;
    const uint64_t mu_scaled = mu_int * scale_den;
    // Double check mu_scaled <= 2^53 so double conversions are exact!
    if (mu_scaled >= (1ULL << 52)) {
        throw std::runtime_error("mu_scaled exceeds exact 53-bit integer range");
    }

    CSRMatrix mat;
    mat.name = spec.name;
    mat.m = m;
    mat.N = N;
    mat.mu = static_cast<double>(mu_int);
    mat.xc = idx3(m / 2, m / 2, m / 2);
    mat.T_final = 40.0;
    mat.ref_Tmax = spec.ref_Tmax;
    mat.spec_delta = 1e-4;
    mat.macro_h = spec.macro_h;

    mat.row_ptr.resize(N + 1);
    const size_t approx_nnz = static_cast<size_t>(N) * 7ULL;
    mat.col_idx.reserve(approx_nnz);
    mat.val_lo.reserve(approx_nnz);
    mat.val_hi.reserve(approx_nnz);

    // Directed rational division p = num / mu_scaled
    const double den_d = static_cast<double>(mu_scaled);
    for (int z = 0; z < m; ++z) {
        for (int y = 0; y < m; ++y) {
            for (int x = 0; x < m; ++x) {
                int i = idx3(x, y, z);
                mat.row_ptr[i] = static_cast<int>(mat.col_idx.size());
                uint64_t exit_sum = 0;

                // Collect symmetric off-diagonals in increasing column order (row i of P^T == col i of P)
                struct Entry { int col; uint64_t num; };
                Entry entries[7];
                int cnt = 0;
                auto push_nb = [&](int nx, int ny, int nz) {
                    uint64_t en = edge_num(x, y, z, nx, ny, nz);
                    exit_sum += en;
                    entries[cnt++] = {idx3(nx, ny, nz), en};
                };
                if (z > 0) push_nb(x, y, z - 1);
                if (y > 0) push_nb(x, y - 1, z);
                if (x > 0) push_nb(x - 1, y, z);
                const int diag_slot = cnt++;
                entries[diag_slot] = {i, 0ULL};
                if (x + 1 < m) push_nb(x + 1, y, z);
                if (y + 1 < m) push_nb(x, y + 1, z);
                if (z + 1 < m) push_nb(x, y, z + 1);
                if (x == m - 1) exit_sum += rob_num;
                if (spec.hetero && y == m - 1) exit_sum += 2ULL * rob_num;
                entries[diag_slot].num = mu_scaled - exit_sum;

                for (int c = 0; c < cnt; ++c) {
                    mat.col_idx.push_back(entries[c].col);
                    const double num_d = static_cast<double>(entries[c].num);
                    double vlo = 0.0, vhi = 0.0;
                    {
                        RoundingGuard g(FE_DOWNWARD);
                        vlo = div_rd(num_d, den_d);
                    }
                    {
                        RoundingGuard g(FE_UPWARD);
                        vhi = div_ru(num_d, den_d);
                    }
                    mat.val_lo.push_back(vlo);
                    mat.val_hi.push_back(vhi);
                }
            }
        }
    }
    mat.row_ptr[N] = static_cast<int>(mat.col_idx.size());
    mat.nnz = static_cast<int>(mat.col_idx.size());

    // Initial max-corner box vector \overline{x}_0 = 1.1 on CORA aux_getInit region, 0.0 elsewhere:
    // x0_lo = fl_down(11/10) <= 11/10 <= fl_up(11/10) = x0_hi bounds the exact support function max_{x0 in Omega_0} <w(t), x0>.
    double x0_top_lo = 0.0, x0_top_hi = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        x0_top_lo = div_rd(11.0, 10.0);
    }
    {
        RoundingGuard g(FE_UPWARD);
        x0_top_hi = div_ru(11.0, 10.0);
    }
    mat.M0 = x0_top_hi;
    mat.x0_lo.assign(N, 0.0);
    mat.x0_hi.assign(N, 0.0);
    const int x_hi = (4 * m) / 10;
    const int y_hi = (2 * m) / 10;
    const int z_hi = (m == 5) ? ((2 * m) / 10) : (m / 10);
    for (int z = 0; z <= z_hi; ++z) {
        for (int y = 0; y <= y_hi; ++y) {
            for (int x = 0; x <= x_hi; ++x) {
                int i = idx3(x, y, z);
                mat.x0_lo[i] = x0_top_lo;
                mat.x0_hi[i] = x0_top_hi;
            }
        }
    }
    return mat;
}

struct StepHistory {
    int nsteps = 0;
    int K = 0;
    double macro_h = 0.0;
    double lam = 0.0;
    double M0 = 0.0;
    // Size nsteps * (K + 1)
    std::vector<double> sks_hi;
    std::vector<double> sks_lo;
    // Size nsteps
    std::vector<double> r_cum;
    std::vector<double> w_l1_hi;
};

struct VerificationResult {
    std::string name;
    int N = 0;
    int nnz = 0;
    double mu = 0.0;
    double macro_h = 0.0;
    int nsteps = 0;
    int K = 0;
    double tail_step_hi = 0.0;
    double r_cum_final = 0.0;
    double L_max = 0.0;
    double U_max = 0.0;
    double gap = 0.0;
    double t_peak_lo = 0.0;
    double t_peak_hi = 0.0;
    int bnb_evals = 0;
    double elapsed_upper_s = 0.0;
    double elapsed_total_s = 0.0;
    double mem_mb = 0.0;
    bool pass_spec = false;
    bool pass_sound = false;
};

// Directed-rounding 1D continuous-time best-first branch-and-bound over all macro-steps.
// Directly executes the Lean-verified master inequality `continuous_partition_upper_enclosure`.
inline void verify_continuous_bnb(const StepHistory& hist, const PoissonBounds& pb_end,
                                  double bb_tol, bool compute_lower,
                                  VerificationResult& out) {
    const int K = hist.K;
    const double lam = hist.lam;
    const auto pk_peak_hi = compute_poisson_peak_hi(K);

    // Precompute exact interval weights at u = 0 and u = lam
    std::vector<double> w0_hi(K + 1, 0.0), w0_lo(K + 1, 0.0);
    w0_hi[0] = 1.0;
    w0_lo[0] = 1.0;

    auto eval_ub = [&](int step, double ua, double ub,
                       const std::vector<double>& wa_hi,
                       const std::vector<double>& wb_hi,
                       double tb_hi) -> double {
        RoundingGuard g(FE_UPWARD);
        const double* sks = &hist.sks_hi[static_cast<size_t>(step) * (K + 1)];
        double acc = 0.0;
        for (int k = 0; k <= K; ++k) {
            double pm = 0.0;
            double kd = static_cast<double>(k);
            if (kd <= ua) pm = wa_hi[k];
            else if (kd >= ub) pm = wb_hi[k];
            else pm = pk_peak_hi[k];
            acc = add_ru(acc, mul_ru(pm, sks[k]));
        }
        double rem = add_ru(mul_ru(hist.w_l1_hi[step], tb_hi), hist.r_cum[step]);
        double extra = mul_ru(hist.M0, rem);
        return add_ru(acc, extra);
    };

    auto eval_pt_lb = [&](int step, const std::vector<double>& w_lo) -> double {
        if (!compute_lower) {
            // Even when running upper-only mode, sks_hi contains upward dot products which are close;
            // to remain 100% sound for pruning ONLY, use sks_lo if computed, else track point_ub as pruning guide.
            return 0.0;
        }
        RoundingGuard g(FE_DOWNWARD);
        const double* sks = &hist.sks_lo[static_cast<size_t>(step) * (K + 1)];
        double acc = 0.0;
        for (int k = 0; k <= K; ++k) {
            acc = add_rd(acc, mul_rd(w_lo[k], sks[k]));
        }
        return acc;
    };

    double global_lb = 0.0;
    if (compute_lower) {
        RoundingGuard g(FE_DOWNWARD);
        for (int s = 0; s < hist.nsteps; ++s) {
            double v = hist.sks_lo[static_cast<size_t>(s) * (K + 1)]; // tau = 0 exact point
            if (v > global_lb) global_lb = v;
        }
    }

    struct Node {
        double ub;
        int step;
        double ua;
        double ub_u;
        PoissonBounds pb_a;
        PoissonBounds pb_b;
    };
    struct NodeCmp {
        bool operator()(const Node& a, const Node& b) const { return a.ub < b.ub; }
    };

    std::priority_queue<Node, std::vector<Node>, NodeCmp> pq;
    PoissonBounds pb0;
    pb0.lo = w0_lo;
    pb0.hi = w0_hi;
    pb0.tail_hi = 0.0;

    // Seed with midpoint lower bound so initial queue is tight
    PoissonBounds pb_mid = compute_poisson_bounds(0.5 * lam, K);
    if (compute_lower) {
        for (int s = 0; s < hist.nsteps; ++s) {
            double pt = eval_pt_lb(s, pb_mid.lo);
            if (pt > global_lb) global_lb = pt;
        }
    }

    int evals = 0;
    for (int s = 0; s < hist.nsteps; ++s) {
        double uval = eval_ub(s, 0.0, lam, pb0.hi, pb_end.hi, pb_end.tail_hi);
        ++evals;
        pq.push(Node{uval, s, 0.0, lam, pb0, pb_end});
    }

    // Track tightest continuous upper bound and earliest termination when upper_only vs full
    double prev_top_ub = pq.top().ub;
    const double max_evals = 200000;
    while (!pq.empty() && evals < max_evals) {
        Node top = pq.top();
        prev_top_ub = top.ub;
        if (compute_lower) {
            if (top.ub <= global_lb + bb_tol) break;
        } else {
            // In upper-only mode, compute scalar upper point estimate only for split termination
            if ((top.ub_u - top.ua) * (hist.macro_h / lam) < 1e-6) break;
        }
        pq.pop();
        double um = 0.5 * (top.ua + top.ub_u);
        if (um <= top.ua || um >= top.ub_u) {
            pq.push(std::move(top));
            break;
        }
        PoissonBounds pb_m = compute_poisson_bounds(um, K);
        if (compute_lower) {
            double pt = eval_pt_lb(top.step, pb_m.lo);
            if (pt > global_lb) global_lb = pt;
        }
        double ub1 = eval_ub(top.step, top.ua, um, top.pb_a.hi, pb_m.hi, pb_m.tail_hi);
        double ub2 = eval_ub(top.step, um, top.ub_u, pb_m.hi, top.pb_b.hi, top.pb_b.tail_hi);
        evals += 2;
        pq.push(Node{ub1, top.step, top.ua, um, std::move(top.pb_a), pb_m});
        pq.push(Node{ub2, top.step, um, top.ub_u, std::move(pb_m), std::move(top.pb_b)});
    }

    const Node& winner = pq.top();
    out.U_max = std::max(winner.ub, prev_top_ub);
    out.L_max = global_lb;
    out.gap = compute_lower ? (out.U_max - out.L_max) : 0.0;
    out.t_peak_lo = winner.step * hist.macro_h + (winner.ua / hist.lam) * hist.macro_h;
    out.t_peak_hi = winner.step * hist.macro_h + (winner.ub_u / hist.lam) * hist.macro_h;
    out.bnb_evals = evals;
    out.r_cum_final = hist.r_cum.empty() ? 0.0 : hist.r_cum.back();
}

} // namespace heat3d
