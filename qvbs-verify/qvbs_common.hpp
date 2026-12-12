#pragma once

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Compile with -frounding-math -fno-fast-math -fno-associative-math -ffp-contract=off
// so fesetround(FE_UPWARD / FE_DOWNWARD) is strictly respected.

namespace qvbs {

struct ExactInterval {
    double lo;
    double hi;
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

__attribute__((noinline)) inline double add_ru(double a, double b) { volatile double va = a, vb = b; return va + vb; }
__attribute__((noinline)) inline double add_rd(double a, double b) { volatile double va = a, vb = b; return va + vb; }
__attribute__((noinline)) inline double sub_ru(double a, double b) { volatile double va = a, vb = b; return va - vb; }
__attribute__((noinline)) inline double sub_rd(double a, double b) { volatile double va = a, vb = b; return va - vb; }
__attribute__((noinline)) inline double mul_ru(double a, double b) { volatile double va = a, vb = b; return va * vb; }
__attribute__((noinline)) inline double mul_rd(double a, double b) { volatile double va = a, vb = b; return va * vb; }
__attribute__((noinline)) inline double div_ru(double a, double b) { volatile double va = a, vb = b; return va / vb; }
__attribute__((noinline)) inline double div_rd(double a, double b) { volatile double va = a, vb = b; return va / vb; }
__attribute__((noinline)) inline double sqrt_ru(double a) { volatile double va = a; return std::sqrt(va); }
__attribute__((noinline)) inline double sqrt_rd(double a) { volatile double va = a; return std::sqrt(va); }

inline void verify_hardware_directed_rounding() {
    volatile double one = 1.0, eps = 1e-17;
    {
        RoundingGuard g(FE_UPWARD);
        volatile double up = one + eps;
        if (!(up > 1.0)) throw std::runtime_error("FE_UPWARD check failed");
    }
    {
        RoundingGuard g(FE_DOWNWARD);
        volatile double dn = one - eps;
        if (!(dn < 1.0)) throw std::runtime_error("FE_DOWNWARD check failed");
    }
}

inline ExactInterval interval_add(ExactInterval a, ExactInterval b) {
    double lo, hi;
    { RoundingGuard g(FE_DOWNWARD); lo = add_rd(a.lo, b.lo); }
    { RoundingGuard g(FE_UPWARD); hi = add_ru(a.hi, b.hi); }
    return {lo, hi};
}

inline ExactInterval interval_sub(ExactInterval a, ExactInterval b) {
    double lo, hi;
    { RoundingGuard g(FE_DOWNWARD); lo = sub_rd(a.lo, b.hi); }
    { RoundingGuard g(FE_UPWARD); hi = sub_ru(a.hi, b.lo); }
    return {lo, hi};
}

inline ExactInterval interval_mul(ExactInterval a, ExactInterval b) {
    if (a.lo >= 0.0 && b.lo >= 0.0) {
        double lo, hi;
        { RoundingGuard g(FE_DOWNWARD); lo = mul_rd(a.lo, b.lo); }
        { RoundingGuard g(FE_UPWARD); hi = mul_ru(a.hi, b.hi); }
        return {lo, hi};
    }
    double lo, hi;
    {
        RoundingGuard g(FE_DOWNWARD);
        double p1 = mul_rd(a.lo, b.lo), p2 = mul_rd(a.lo, b.hi);
        double p3 = mul_rd(a.hi, b.lo), p4 = mul_rd(a.hi, b.hi);
        lo = std::min({p1, p2, p3, p4});
    }
    {
        RoundingGuard g(FE_UPWARD);
        double p1 = mul_ru(a.lo, b.lo), p2 = mul_ru(a.lo, b.hi);
        double p3 = mul_ru(a.hi, b.lo), p4 = mul_ru(a.hi, b.hi);
        hi = std::max({p1, p2, p3, p4});
    }
    return {lo, hi};
}

inline ExactInterval interval_div(ExactInterval a, ExactInterval b) {
    if (b.lo <= 0.0 && b.hi >= 0.0) {
        throw std::runtime_error("Interval division by a denominator containing zero");
    }
    double lo, hi;
    {
        RoundingGuard g(FE_DOWNWARD);
        double p1 = div_rd(a.lo, b.lo), p2 = div_rd(a.lo, b.hi);
        double p3 = div_rd(a.hi, b.lo), p4 = div_rd(a.hi, b.hi);
        lo = std::min({p1, p2, p3, p4});
    }
    {
        RoundingGuard g(FE_UPWARD);
        double p1 = div_ru(a.lo, b.lo), p2 = div_ru(a.lo, b.hi);
        double p3 = div_ru(a.hi, b.lo), p4 = div_ru(a.hi, b.hi);
        hi = std::max({p1, p2, p3, p4});
    }
    return {lo, hi};
}

inline ExactInterval interval_pow(ExactInterval base, ExactInterval exp_iv) {
    double e_f = std::floor(exp_iv.lo);
    if (exp_iv.lo == exp_iv.hi && exp_iv.lo == e_f && e_f >= 0.0 && e_f <= 1024.0) {
        int e = static_cast<int>(e_f);
        ExactInterval res{1.0, 1.0}, b = base;
        while (e > 0) {
            if (e & 1) res = interval_mul(res, b);
            e >>= 1;
            if (e > 0) b = interval_mul(b, b);
        }
        return res;
    }
    if (exp_iv.lo == exp_iv.hi && exp_iv.lo == e_f && e_f < 0.0 && e_f >= -1024.0) {
        int e = static_cast<int>(-e_f);
        ExactInterval res{1.0, 1.0}, b = base;
        while (e > 0) {
            if (e & 1) res = interval_mul(res, b);
            e >>= 1;
            if (e > 0) b = interval_mul(b, b);
        }
        return interval_div({1.0, 1.0}, res);
    }
    if (base.lo == 1.0 && base.hi == 1.0) {
        return {1.0, 1.0};
    }
    if (base.lo == 0.0 && base.hi == 0.0 && exp_iv.lo > 0.0) {
        return {0.0, 0.0};
    }
    if (exp_iv.lo == 0.5 && exp_iv.hi == 0.5 && base.lo >= 0.0) {
        double lo, hi;
        { RoundingGuard g(FE_DOWNWARD); lo = sqrt_rd(base.lo); }
        { RoundingGuard g(FE_UPWARD); hi = sqrt_ru(base.hi); }
        return {lo, hi};
    }
    double c1 = std::pow(base.lo, exp_iv.lo);
    double c2 = std::pow(base.lo, exp_iv.hi);
    double c3 = std::pow(base.hi, exp_iv.lo);
    double c4 = std::pow(base.hi, exp_iv.hi);
    double lo = std::nextafter(std::min({c1, c2, c3, c4}), -INFINITY);
    double hi = std::nextafter(std::max({c1, c2, c3, c4}), INFINITY);
    return {lo, hi};
}

struct PoissonBounds {
    std::vector<double> lo;
    std::vector<double> hi;
    double tail_hi = 0.0;
    std::vector<double> tau_lo;
    std::vector<double> tau_hi;
    double cum_tail_hi = 0.0;
};

// Computes BOTH Poisson point weights p_k(u) and cumulative tails tau_k(u) = 1 - sum_{j<=k} p_j(u)
// for u in [u_lo, u_hi] (or exact u when u_lo == u_hi).
// When u_lo < u_hi, u_hi increases tau_k(u) and p_k is unimodally bounded on [u_lo, u_hi].
inline PoissonBounds compute_poisson_bounds_interval(double u_lo, double u_hi, int K, bool need_cum = false) {
    PoissonBounds res;
    res.lo.assign(K + 1, 0.0);
    res.hi.assign(K + 1, 0.0);
    if (need_cum) {
        res.tau_lo.assign(K + 1, 0.0);
        res.tau_hi.assign(K + 1, 0.0);
    }
    auto single = [&](double u) {
        std::vector<double> lo(K + 1, 0.0), hi(K + 1, 0.0);
        if (u == 0.0) { lo[0] = 1.0; hi[0] = 1.0; return std::make_pair(lo, hi); }
        int m0 = std::min(K, static_cast<int>(std::floor(u)));
        // Relative Poisson masses, normalized by a certified interval for
        // their infinite sum. Starting at the mode avoids exp(-u) underflow.
        lo[m0] = hi[m0] = 1.0;
        auto fill = [&](std::vector<double> &mass, bool upper) {
            RoundingGuard g(upper ? FE_UPWARD : FE_DOWNWARD);
            for (int k = m0; k > 0; --k)
                mass[k - 1] = upper ? div_ru(mul_ru(mass[k], k), u) : div_rd(mul_rd(mass[k], k), u);
            for (int k = m0; k < K; ++k)
                mass[k + 1] = upper ? div_ru(mul_ru(mass[k], u), k + 1) : div_rd(mul_rd(mass[k], u), k + 1);
            // Pairwise summation keeps the normalization accurate at the mode.
            auto tree = [&](auto &&self, int a, int b) -> double {
                if (b - a == 1)
                    return mass[a];
                int mid = a + (b - a) / 2;
                double x = self(self, a, mid), y = self(self, mid, b);
                return upper ? add_ru(x, y) : add_rd(x, y);
            };
            return tree(tree, 0, K + 1);
        };
        double sum_lo = fill(lo, false), sum_hi = fill(hi, true);
        // Beyond K the successive ratios are bounded by u/(K+1).
        // The caller always chooses K larger than the upper Poisson mean.
        if (!(u < K + 1.0))
            throw std::runtime_error("Poisson window ends before mode");
        const auto denom = interval_sub({K + 1.0, K + 1.0}, {u, u});
        {
            RoundingGuard g(FE_UPWARD);
            sum_hi = add_ru(sum_hi, div_ru(mul_ru(hi[K], u), denom.lo));
            for (double &x : hi)
                x = div_ru(x, sum_lo);
        }
        {
            RoundingGuard g(FE_DOWNWARD);
            for (double &x : lo)
                x = div_rd(x, sum_hi);
        }
        return std::make_pair(lo, hi);
    };

    if (u_lo == u_hi) {
        auto [lo, hi] = single(u_lo);
        res.lo = std::move(lo);
        res.hi = std::move(hi);
    } else {
        auto [la, ha] = single(u_lo);
        auto [lb, hb] = single(u_hi);
        // On [u_lo, u_hi], p_k attains minimum at one endpoint, and maximum at endpoint or k
        // (for u_lo <= k <= u_hi we can evaluate p_k(k) if needed; u_hi - u_lo is 1-2 ULPs!).
        // If k lies strictly inside (u_lo, u_hi), evaluate single(k) directly (at most 1 integer!).
        for (int k = 0; k <= K; ++k) {
            res.lo[k] = std::min(la[k], lb[k]);
            double kd = static_cast<double>(k);
            if (kd <= u_lo) res.hi[k] = ha[k];
            else if (kd >= u_hi) res.hi[k] = hb[k];
            else {
                auto [lk, hk] = single(kd);
                res.hi[k] = std::max({ha[k], hb[k], hk[k]});
            }
        }
    }

    // Tail of p_k: tau_K(u) is monotone increasing in u, so tau_K(u) <= 1 - sum_{k<=K} p_k_lo(u_hi)
    auto [lo_hi, hi_hi] = (u_lo == u_hi) ? std::make_pair(res.lo, res.hi) : single(u_hi);
    double sum_lo_hi = 0.0;
    {
        RoundingGuard g(FE_DOWNWARD);
        for (int k = 0; k <= K; ++k) sum_lo_hi = add_rd(sum_lo_hi, lo_hi[k]);
    }
    {
        RoundingGuard g(FE_UPWARD);
        double t = sub_ru(1.0, sum_lo_hi);
        res.tail_hi = (t < 0.0) ? 0.0 : t;
    }

    const auto last_denom = interval_sub({K + 1.0, K + 1.0}, {u_hi, u_hi});
    {
        RoundingGuard g(FE_UPWARD);
        res.tail_hi = std::min(res.tail_hi, div_ru(mul_ru(hi_hi[K], u_hi), last_denom.lo));
    }

    if (need_cum) {
        // tau_k(u) = 1 - sum_{j<=k} p_j(u) is monotone increasing in u >= 0!
        // Thus for all u in [u_lo, u_hi]:
        //   tau_k_lo(u_lo) <= tau_k(u_lo) <= tau_k(u) <= tau_k(u_hi) <= tau_k_hi(u_hi).
        auto [lo_a, hi_a] = (u_lo == u_hi) ? std::make_pair(res.lo, res.hi) : single(u_lo);
        double pref_hi_a = 0.0, pref_lo_b = 0.0, sum_tau_lo = 0.0;
        for (int k = 0; k <= K; ++k) {
            { RoundingGuard g(FE_UPWARD); pref_hi_a = add_ru(pref_hi_a, hi_a[k]); }
            { RoundingGuard g(FE_DOWNWARD); pref_lo_b = add_rd(pref_lo_b, lo_hi[k]); }
            double tl = 0.0, th = 0.0;
            { RoundingGuard g(FE_DOWNWARD); tl = sub_rd(1.0, pref_hi_a); if (tl < 0.0) tl = 0.0; }
            { RoundingGuard g(FE_UPWARD); th = sub_ru(1.0, pref_lo_b); if (th < 0.0) th = 0.0; }
            res.tau_lo[k] = tl;
            res.tau_hi[k] = th;
            { RoundingGuard g(FE_DOWNWARD); sum_tau_lo = add_rd(sum_tau_lo, tl); }
        }
        {
            RoundingGuard g(FE_UPWARD);
            double ct = sub_ru(u_hi, sum_tau_lo);
            res.cum_tail_hi = (ct < 0.0) ? 0.0 : ct;
        }
        // Intersect complement-based tails with backward sums of point masses.
        double tail_lo = 0.0, tail_hi = res.tail_hi;
        for (int k = K; k >= 0; --k) {
            res.tau_lo[k] = std::max(res.tau_lo[k], tail_lo);
            res.tau_hi[k] = std::min(res.tau_hi[k], tail_hi);
            {
                RoundingGuard g(FE_DOWNWARD);
                tail_lo = add_rd(tail_lo, lo_a[k]);
            }
            {
                RoundingGuard g(FE_UPWARD);
                tail_hi = add_ru(tail_hi, hi_hi[k]);
            }
        }
        // Sum of the remaining tails is bounded by tail_K * r/(1-r).
        {
            RoundingGuard g(FE_UPWARD);
            res.cum_tail_hi = std::min(res.cum_tail_hi, div_ru(mul_ru(res.tail_hi, u_hi), last_denom.lo));
        }
    }
    return res;
}

// =========================================================================
// QIR1 Model & Bytecode VM
// =========================================================================

enum : uint32_t {
    OP_CONST = 0, OP_VAR = 1, OP_ADD = 2, OP_SUB = 3, OP_MUL = 4, OP_DIV = 5,
    OP_MOD = 6, OP_POW = 7, OP_MIN = 8, OP_MAX = 9, OP_FLOOR = 10, OP_CEIL = 11,
    OP_ABS = 12, OP_NEG = 13, OP_EQ = 14, OP_NEQ = 15, OP_LT = 16, OP_LE = 17,
    OP_GT = 18, OP_GE = 19, OP_AND = 20, OP_OR = 21, OP_NOT = 22, OP_ITE = 23,
    OP_IMP = 24, OP_LOG = 25
};

enum : uint32_t { MODEL_DTMC = 0, MODEL_CTMC = 1, MODEL_MDP = 2 };
enum : uint32_t {
    PROP_PROB_UNBOUNDED = 0, PROP_PROB_TIME_BOUNDED = 1, PROP_PROB_STEP_BOUNDED = 2,
    PROP_EXP_TIME_INSTANT = 3, PROP_EXP_CUM_TIME = 4, PROP_EXP_STEP_INSTANT = 5, PROP_EXP_REACH = 6, PROP_STEADY = 7, PROP_KILLED_PREFIX = 8
};
enum : uint32_t { FILTER_VALUES = 0, FILTER_MIN = 1, FILTER_MAX = 2, FILTER_AVG = 3 };
enum : uint32_t { ACC_NONE = 0, ACC_TIME = 1, ACC_STEPS = 2, ACC_EXIT = 3 };

struct BCSpan { uint32_t off; uint32_t len; };

struct VarSpec {
    uint8_t is_bounded;
    int64_t lo;
    int64_t hi;
    int64_t init_val;
};

struct AssignEntry {
    uint32_t var_id;
    BCSpan val;
};

struct DestSpec {
    BCSpan prob;
    BCSpan erew;
    std::vector<std::vector<AssignEntry>> batches;
};

struct EdgeSpec {
    int32_t aut_idx;
    int32_t src_loc;
    int32_t act_id;
    bool unit_mass = false;
    std::vector<std::pair<int,int>> guard_key;
    BCSpan guard;
    BCSpan rate;
    std::vector<DestSpec> dests;
};

struct QIRModel {
    uint32_t model_type = 0, prop_kind = 0, is_max = 0, filter_op = 0, acc_mode = 0;
    uint32_t has_time_lower = 0, use_var_bounds = 0;
    uint32_t n_vars = 0, n_automata = 0, n_init = 0, n_edges = 0, n_syncs = 0, step_bound = 0;
    double time_lo = 0.0, time_hi = 0.0, t_hi_intv_lo = 0.0, t_hi_intv_hi = 0.0;
    BCSpan safe_bc{}, goal_bc{}, state_rew_bc{};
    std::vector<ExactInterval> consts;
    std::vector<uint32_t> bc;
    std::vector<VarSpec> vars;
    std::vector<int32_t> aut_loc_var;
    std::vector<int32_t> init_states; // flat n_init * n_vars
    std::vector<EdgeSpec> edges;
    std::vector<int32_t> syncs;       // flat n_syncs * n_automata
};

inline QIRModel load_qir(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open QIR file: " + path);
    auto rd = [&](void* dst, size_t n) {
        if (!in.read(reinterpret_cast<char*>(dst), n)) throw std::runtime_error("Unexpected EOF in QIR");
    };
    auto r_u8 = [&]() { uint8_t v; rd(&v, 1); return v; };
    auto r_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
    auto r_i32 = [&]() { int32_t v; rd(&v, 4); return v; };
    auto r_i64 = [&]() { int64_t v; rd(&v, 8); return v; };
    auto r_f64 = [&]() { double v; rd(&v, 8); return v; };

    char magic[4];
    rd(magic, 4);
    bool has_metadata = std::memcmp(magic, "QIR2", 4) == 0;
    if (!has_metadata && std::memcmp(magic, "QIR1", 4) != 0) throw std::runtime_error("Bad QIR magic");

    QIRModel m;
    m.model_type = r_u32();
    m.prop_kind = r_u32();
    m.is_max = r_u32();
    m.filter_op = r_u32();
    m.acc_mode = r_u32();
    m.has_time_lower = r_u32();
    m.use_var_bounds = r_u32();
    m.n_vars = r_u32();
    m.n_automata = r_u32();
    m.n_init = r_u32();
    m.n_edges = r_u32();
    m.n_syncs = r_u32();
    m.step_bound = r_u32();
    m.time_lo = r_f64();
    m.time_hi = r_f64();
    m.t_hi_intv_lo = r_f64();
    m.t_hi_intv_hi = r_f64();

    m.safe_bc = {r_u32(), r_u32()};
    m.goal_bc = {r_u32(), r_u32()};
    m.state_rew_bc = {r_u32(), r_u32()};

    uint32_t n_consts = r_u32();
    uint32_t n_bc = r_u32();
    m.consts.resize(n_consts);
    for (uint32_t i = 0; i < n_consts; ++i) {
        double lo = r_f64(), hi = r_f64();
        m.consts[i] = {lo, hi};
    }
    m.bc.resize(n_bc);
    if (n_bc > 0) rd(m.bc.data(), static_cast<size_t>(n_bc) * 4);

    m.vars.resize(m.n_vars);
    for (uint32_t i = 0; i < m.n_vars; ++i) {
        m.vars[i].is_bounded = r_u8();
        m.vars[i].lo = r_i64();
        m.vars[i].hi = r_i64();
        m.vars[i].init_val = r_i64();
    }
    m.aut_loc_var.resize(m.n_automata);
    if (m.n_automata > 0) rd(m.aut_loc_var.data(), static_cast<size_t>(m.n_automata) * 4);

    m.init_states.resize(static_cast<size_t>(m.n_init) * m.n_vars);
    if (!m.init_states.empty()) rd(m.init_states.data(), m.init_states.size() * 4);

    m.edges.resize(m.n_edges);
    for (uint32_t i = 0; i < m.n_edges; ++i) {
        EdgeSpec& e = m.edges[i];
        e.aut_idx = r_i32();
        e.src_loc = r_i32();
        e.act_id = r_i32();
        e.guard = {r_u32(), r_u32()};
        e.rate = {r_u32(), r_u32()};
        uint32_t nd = r_u32();
        e.unit_mass = r_u32() == 1 && has_metadata;
        if (has_metadata) {
            uint32_t n = r_u32();
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t var = r_u32();
                if (var >= m.n_vars) throw std::runtime_error("Invalid guard key");
                e.guard_key.emplace_back(var, r_i32());
            }
        }
        e.dests.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            DestSpec& ds = e.dests[d];
            ds.prob = {r_u32(), r_u32()};
            ds.erew = {r_u32(), r_u32()};
            uint32_t nb = r_u32();
            ds.batches.resize(nb);
            for (uint32_t b = 0; b < nb; ++b) {
                uint32_t na = r_u32();
                ds.batches[b].resize(na);
                for (uint32_t a = 0; a < na; ++a) {
                    ds.batches[b][a].var_id = r_u32();
                    ds.batches[b][a].val = {r_u32(), r_u32()};
                }
            }
        }
    }
    m.syncs.resize(static_cast<size_t>(m.n_syncs) * m.n_automata);
    if (!m.syncs.empty()) rd(m.syncs.data(), m.syncs.size() * 4);
    return m;
}

inline ExactInterval eval_bc(const QIRModel& m, const BCSpan& span, const int32_t* st) {
    ExactInterval stk[128];
    int sp = 0;
    const uint32_t* code = m.bc.data() + span.off;
    uint32_t len = span.len;
    for (uint32_t pc = 0; pc < len; ++pc) {
        uint32_t op = code[pc];
        switch (op) {
            case OP_CONST: {
                uint32_t ci = code[++pc];
                stk[sp++] = m.consts[ci];
                break;
            }
            case OP_VAR: {
                uint32_t vi = code[++pc];
                double d = static_cast<double>(st[vi]);
                stk[sp++] = {d, d};
                break;
            }
            case OP_ADD: { auto r = stk[--sp]; stk[sp - 1] = interval_add(stk[sp - 1], r); break; }
            case OP_SUB: { auto r = stk[--sp]; stk[sp - 1] = interval_sub(stk[sp - 1], r); break; }
            case OP_MUL: { auto r = stk[--sp]; stk[sp - 1] = interval_mul(stk[sp - 1], r); break; }
            case OP_DIV: { auto r = stk[--sp]; stk[sp - 1] = interval_div(stk[sp - 1], r); break; }
            case OP_MOD: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                int64_t a = std::llround(l.lo), b = std::llround(r.lo);
                double v = (b != 0) ? static_cast<double>(a % b) : 0.0;
                stk[sp - 1] = {v, v};
                break;
            }
            case OP_POW: { auto r = stk[--sp]; stk[sp - 1] = interval_pow(stk[sp - 1], r); break; }
            case OP_MIN: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {std::min(l.lo, r.lo), std::min(l.hi, r.hi)};
                break;
            }
            case OP_MAX: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {std::max(l.lo, r.lo), std::max(l.hi, r.hi)};
                break;
            }
            case OP_FLOOR: { stk[sp - 1] = {std::floor(stk[sp - 1].lo), std::floor(stk[sp - 1].hi)}; break; }
            case OP_CEIL: { stk[sp - 1] = {std::ceil(stk[sp - 1].lo), std::ceil(stk[sp - 1].hi)}; break; }
            case OP_ABS: {
                auto a = stk[sp - 1];
                if (a.lo >= 0.0) stk[sp - 1] = a;
                else if (a.hi <= 0.0) stk[sp - 1] = {-a.hi, -a.lo};
                else stk[sp - 1] = {0.0, std::max(-a.lo, a.hi)};
                break;
            }
            case OP_NEG: { auto a = stk[sp - 1]; stk[sp - 1] = {-a.hi, -a.lo}; break; }
            case OP_EQ: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                double lo = (l.lo == r.lo && l.lo == l.hi && r.lo == r.hi) ? 1.0 : 0.0;
                double hi = (l.hi < r.lo || r.hi < l.lo) ? 0.0 : 1.0;
                stk[sp - 1] = {lo, hi};
                break;
            }
            case OP_NEQ: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                double lo = (l.hi < r.lo || r.hi < l.lo) ? 1.0 : 0.0;
                double hi = (l.lo == r.lo && l.lo == l.hi && r.lo == r.hi) ? 0.0 : 1.0;
                stk[sp - 1] = {lo, hi};
                break;
            }
            case OP_LT: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.hi < r.lo) ? 1.0 : 0.0, (l.lo < r.hi) ? 1.0 : 0.0};
                break;
            }
            case OP_LE: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.hi <= r.lo) ? 1.0 : 0.0, (l.lo <= r.hi) ? 1.0 : 0.0};
                break;
            }
            case OP_GT: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.lo > r.hi) ? 1.0 : 0.0, (l.hi > r.lo) ? 1.0 : 0.0};
                break;
            }
            case OP_GE: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.lo >= r.hi) ? 1.0 : 0.0, (l.hi >= r.lo) ? 1.0 : 0.0};
                break;
            }
            case OP_AND: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.lo != 0.0 && r.lo != 0.0) ? 1.0 : 0.0, (l.hi != 0.0 && r.hi != 0.0) ? 1.0 : 0.0};
                break;
            }
            case OP_OR: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.lo != 0.0 || r.lo != 0.0) ? 1.0 : 0.0, (l.hi != 0.0 || r.hi != 0.0) ? 1.0 : 0.0};
                break;
            }
            case OP_NOT: {
                auto a = stk[sp - 1];
                stk[sp - 1] = {(a.hi == 0.0) ? 1.0 : 0.0, (a.lo == 0.0) ? 1.0 : 0.0};
                break;
            }
            case OP_IMP: {
                auto r = stk[--sp]; auto l = stk[sp - 1];
                stk[sp - 1] = {(l.hi == 0.0 || r.lo != 0.0) ? 1.0 : 0.0, (l.lo == 0.0 || r.hi != 0.0) ? 1.0 : 0.0};
                break;
            }
            case OP_ITE: {
                auto el = stk[--sp]; auto th = stk[--sp]; auto cond = stk[sp - 1];
                if (cond.lo != 0.0) stk[sp - 1] = th;
                else if (cond.hi == 0.0) stk[sp - 1] = el;
                else stk[sp - 1] = {std::min(th.lo, el.lo), std::max(th.hi, el.hi)};
                break;
            }
            default:
                throw std::runtime_error("Unknown VM opcode");
        }
    }
    return stk[0];
}

inline bool eval_bool(const QIRModel& m, const BCSpan& span, const int32_t* st) {
    ExactInterval iv = eval_bc(m, span, st);
    if (iv.lo != iv.hi) {
        throw std::runtime_error("Indeterminate boolean interval during exact state predicate evaluation");
    }
    return iv.lo != 0.0;
}

inline int64_t eval_int(const QIRModel& m, const BCSpan& span, const int32_t* st) {
    ExactInterval iv = eval_bc(m, span, st);
    return static_cast<int64_t>(std::llround(0.5 * (iv.lo + iv.hi)));
}

} // namespace qvbs
