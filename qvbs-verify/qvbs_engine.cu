#include "qvbs_common.hpp"

#include <cuda_runtime.h>
#include <omp.h>
#include <map>
#include <bit>
#include <unordered_map>

constexpr int kBlockSize = 256;

namespace gpu {

__device__ __forceinline__ double block_max(double val) {
    __shared__ double sdata[kBlockSize];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    for (int off = kBlockSize >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            if (sdata[tid + off] > sdata[tid]) sdata[tid] = sdata[tid + off];
        }
        __syncthreads();
    }
    return sdata[0];
}

__device__ __forceinline__ int block_sum_int(int val) {
    __shared__ int sdata[kBlockSize];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    for (int off = kBlockSize >> 1; off > 0; off >>= 1) {
        if (tid < off) sdata[tid] += sdata[tid + off];
        __syncthreads();
    }
    return sdata[0];
}

__global__ void reduce_max_scalar(int n, const double* __restrict__ in, double* __restrict__ out) {
    double m = 0.0;
    for (int idx = threadIdx.x; idx < n; idx += kBlockSize) {
        if (in[idx] > m) m = in[idx];
    }
    double tot = block_max(m);
    if (threadIdx.x == 0) *out = tot;
}

__global__ void reduce_sum_int_scalar(int n, const int* __restrict__ in, int* __restrict__ out) {
    int s = 0;
    for (int idx = threadIdx.x; idx < n; idx += kBlockSize) s += in[idx];
    int tot = block_sum_int(s);
    if (threadIdx.x == 0) *out = tot;
}

// Bernstein coefficients occupy one group of eight lanes per CSR row.
// The residual checker uses the exact identity for the derivative in the
// degree-seven Bernstein basis, including its two one-sided endpoint terms.
constexpr int degree = 7, lanes = degree + 1;

__global__ void seed_polynomial(int n, const double *start, double *poly) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n * lanes)
        poly[k] = start[k / lanes];
}

// Extend the last accepted polynomial onto the new slab by its endpoint
// differences. Extrapolation only initializes the untrusted collocation solve.
__global__ void extrapolate_slab(int n, double ratio, const double *previous, double *dst) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, i = k / lanes, j = k % lanes;
    if (i >= n)
        return;
    double d = previous[k], value = __shfl_sync(__activemask(), d, degree, lanes), weight = 1;
    for (int l = 1; l <= degree; ++l) {
        double left = __shfl_up_sync(__activemask(), d, 1, lanes);
        d -= left;
        weight *= ratio * double(j - l + 1) / l;
        value += weight * __shfl_sync(__activemask(), d, degree, lanes);
    }
    dst[k] = value;
}

__global__ void radau_sweep(int count, const int *order, const int *rows, const int *cols,
                            const double *rates, double fast, const int *diagonal, const double *table,
                            double h, const double *src, double *dst) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x, row = thread / lanes, j = thread % lanes;
    if (row >= count)
        return;
    int i = order[row], k = i * lanes + j;
    double rhs = 0;
    for (int p = rows[i]; p < rows[i + 1]; ++p) {
        if (cols[p] == i)
            continue;
        const double *values = rates[p] >= fast ? dst : src;
        rhs += rates[p] * values[lanes * cols[p] + j];
    }
    const double *weights = table + (diagonal[i] * lanes + j) * (lanes + 1);
    double value = weights[lanes] * src[i * lanes];
    for (int l = 0; l < lanes; ++l)
        value += weights[l] * __shfl_sync(__activemask(), rhs * h, l, lanes);
    dst[k] = value;
}

__global__ void polynomial_defect(int n, const int *rows, const int *cols, const double *lo, const double *hi,
                                  double h, const double *c, const double *start, double *maxima) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, i = k / lanes, j = k % lanes;
    double error = 0;
    if (i < n) {
        double l = 0, u = 0, v = c[k];
        for (int p = rows[i]; p < rows[i + 1]; ++p) {
            double w = c[cols[p] * lanes + j];
            double dl = __dsub_rd(w, v), du = __dsub_ru(w, v);
            l = __fma_rd(dl, dl < 0 ? hi[p] : lo[p], l);
            u = __fma_ru(du, du < 0 ? lo[p] : hi[p], u);
        }
        l = __dmul_rd(h, l);
        u = __dmul_ru(h, u);
        // Subtract (m-j)(c[j+1]-c[j])+j(c[j]-c[j-1]).
        double after = c[k + (j < degree)], before = c[k - (j > 0)];
        l = __fma_rd(degree - j, __dsub_rd(v, after), l);
        u = __fma_ru(degree - j, __dsub_ru(v, after), u);
        l = __fma_rd(j, __dsub_rd(before, v), l);
        u = __fma_ru(j, __dsub_ru(before, v), u);
        error = (isfinite(l) && isfinite(u) && (j != 0 || v == start[i])) ? fmax(-l, u) : INFINITY;
    }
    double mx = block_max(error);
    if (threadIdx.x == 0)
        maxima[blockIdx.x] = mx;
}

__global__ void accept_polynomial(int n, const double *c, double *start) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        start[i] = c[i * lanes + degree];
}

__global__ void uniformization_start(int n, double wl, double wu, double *lower, double *upper,
                                     double *power_l, double *power_u, double *maxima) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double u = 0;
    if (i < n) {
        double l = lower[i];
        u = upper[i];
        power_l[i] = l;
        power_u[i] = u;
        lower[i] = __dmul_rd(wl, l);
        upper[i] = __dmul_ru(wu, u);
    }
    double max_value = block_max(u);
    if (threadIdx.x == 0)
        maxima[blockIdx.x] = max_value;
}

__global__ void uniformization_step(int n, const int *rows, const int *cols, const double *pl,
                                    const double *pu, const double *l, const double *u, double *nl,
                                    double *nu, double wl, double wu, double *lower, double *upper) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double low = 0, high = 0;
    for (int k = rows[i]; k < rows[i + 1]; ++k) {
        int j = cols[k];
        low = __fma_rd(pl[k], l[j], low);
        high = __fma_ru(pu[k], u[j], high);
    }
    nl[i] = low;
    nu[i] = high;
    lower[i] = __fma_rd(wl, low, lower[i]);
    upper[i] = __fma_ru(wu, high, upper[i]);
}

// Dirichlet problems killed on the goal and on one frequently visited state.
// The hitting probability and mean excursion duration give a proposal for
// the affine comparison z(s)=bias+s*drift.
__global__ void excursion_step(int n, const int *rows, const int *cols, const double *rate,
                               const uint8_t *goal, int anchor, double slack, const double2 *current,
                               double2 *next) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (goal[i] || i == anchor) {
        next[i] = make_double2(goal[i], 0);
        return;
    }
    double p = 0, b = 1, exit = 0;
    for (int j = rows[i]; j < rows[i + 1]; ++j) {
        if (cols[j] == i)
            continue;
        double r = rate[j];
        double2 v = current[cols[j]];
        exit += r;
        p += r * v.x;
        b += r * v.y;
    }
    next[i] = exit > slack ? make_double2(p / (exit - slack), b / exit) : make_double2(0, 0);
}
__global__ void bias_residual(int n, const int *rows, const int *cols, const double *lo, const double *hi,
                              const uint8_t *goal, const double *bias, double *maxima) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double q = 0;
    if (i < n) {
        double v = bias[i];
        for (int p = rows[i]; p < rows[i + 1]; ++p) {
            double d = __dsub_ru(bias[cols[p]], v);
            q = __fma_ru(d < 0 ? lo[p] : hi[p], d, q);
        }
        if (!isfinite(v) || !isfinite(q) || !(v >= double(goal[i])))
            q = INFINITY;
    }
    double m = block_max(fmax(0., q));
    if (threadIdx.x == 0)
        maxima[blockIdx.x] = m;
}

// Forward matrix-vector accumulation (CTMC uniformization)
__global__ void ctmc_init_acc_ru(int N, double pw0_hi, const double* __restrict__ v,
                                     double* __restrict__ cur, double* __restrict__ acc,
                                     double* __restrict__ blk_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double vi = 0.0;
    if (i < N) {
        vi = v[i];
        cur[i] = vi;
        acc[i] = __dmul_ru(pw0_hi, vi);
    }
    double bm = block_max(vi);
    if (threadIdx.x == 0) blk_max[blockIdx.x] = bm;
}

__global__ void ctmc_init_acc_rd(int N, double pw0_lo, const double* __restrict__ v,
                                     double* __restrict__ cur, double* __restrict__ acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        double vi = v[i];
        cur[i] = vi;
        acc[i] = __dmul_rd(pw0_lo, vi);
    }
}

__global__ void ctmc_spmv_accum_ru(int N, double pwk_hi,
                                       const int* __restrict__ row_ptr,
                                       const int* __restrict__ col_idx,
                                       const double* __restrict__ val_hi,
                                       const double* __restrict__ cur,
                                       double* __restrict__ nxt,
                                       double* __restrict__ acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int beg = row_ptr[i], end = row_ptr[i + 1];
        double sum = 0.0;
        for (int p = beg; p < end; ++p) {
            sum = __dadd_ru(sum, __dmul_ru(val_hi[p], cur[col_idx[p]]));
        }
        nxt[i] = sum;
        acc[i] = __dadd_ru(acc[i], __dmul_ru(pwk_hi, sum));
    }
}

__global__ void ctmc_spmv_accum_rd(int N, double pwk_lo,
                                       const int* __restrict__ row_ptr,
                                       const int* __restrict__ col_idx,
                                       const double* __restrict__ val_lo,
                                       const double* __restrict__ cur,
                                       double* __restrict__ nxt,
                                       double* __restrict__ acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int beg = row_ptr[i], end = row_ptr[i + 1];
        double sum = 0.0;
        for (int p = beg; p < end; ++p) {
            sum = __dadd_rd(sum, __dmul_rd(val_lo[p], cur[col_idx[p]]));
        }
        nxt[i] = sum;
        acc[i] = __dadd_rd(acc[i], __dmul_rd(pwk_lo, sum));
    }
}

__global__ void vec_add_ru(int N, const double* __restrict__ a, const double* __restrict__ b,
                           double* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __dadd_ru(a[i], b[i]);
}

__global__ void vec_add_rd(int N, const double* __restrict__ a, const double* __restrict__ b,
                           double* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __dadd_rd(a[i], b[i]);
}

// MDP / DTMC Bellman kernels (1 thread per action choice, then 1 thread per state)
// A single initial distribution can have thousands of successors. Sum long
// rows across a block, rounding every partial sum and tree addition outward.
constexpr int wide_row_threshold = 512;

template<bool Upper, bool Coupled>
__global__ void bellman_wide_rows(const int* actions, const int* rows, const int* col,
                                  const uint8_t* normalized, const double* lo, const double* hi,
                                  const double* reward, const double* values, double* result) {
    int a = actions[blockIdx.x];
    int begin = rows[a], end = rows[a+1];
    double pivot = Coupled && normalized[a] ? values[col[end-1]] : 0.0;
    double sum = 0.0;
    for (int k = begin + threadIdx.x; k < end; k += blockDim.x) {
        double v = values[col[k]];
        double delta = Upper ? __dsub_ru(v,pivot) : __dsub_rd(v,pivot);
        double p = ((delta >= 0) == Upper) ? hi[k] : lo[k];
        sum = Upper ? __dadd_ru(sum,__dmul_ru(p,delta)) : __dadd_rd(sum,__dmul_rd(p,delta));
    }
    __shared__ double partial[kBlockSize];
    int lane = threadIdx.x;
    partial[lane] = sum;
    __syncthreads();
    for (int stride = kBlockSize/2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] = Upper
            ? __dadd_ru(partial[lane],partial[lane+stride])
            : __dadd_rd(partial[lane],partial[lane+stride]);
        __syncthreads();
    }
    if (lane == 0) result[a] = Upper
        ? __dadd_ru(reward[a],__dadd_ru(pivot,partial[0]))
        : __dadd_rd(reward[a],__dadd_rd(pivot,partial[0]));
}

template<bool Upper, bool Coupled = true>
__global__ void bellman_act_eval(int M_act, const int* rows, const int* col,
                                 const uint8_t* normalized, const double* lo, const double* hi,
                                 const double* reward, const double* values, double* result) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= M_act) return;
    int begin = rows[a], end = rows[a + 1];
    if (end - begin >= wide_row_threshold) return;
    if (!Coupled || !normalized[a] || begin == end) {
        double sum = reward[a];
        for (int k = begin; k < end; ++k) {
            double v = values[col[k]];
            double p = ((v >= 0) == Upper) ? hi[k] : lo[k];
            sum = Upper ? __dadd_ru(sum, __dmul_ru(p, v)) : __dadd_rd(sum, __dmul_rd(p, v));
        }
        result[a] = sum;
        return;
    }
    double pivot = values[col[end - 1]];
    double sum = Upper ? __dadd_ru(reward[a], pivot) : __dadd_rd(reward[a], pivot);
    double entrywise = reward[a];
    for (int k = begin; k < end; ++k) {
        double v = values[col[k]];
        double weight = ((v >= 0) == Upper) ? hi[k] : lo[k];
        entrywise = Upper ? __dadd_ru(entrywise, __dmul_ru(weight, v))
                          : __dadd_rd(entrywise, __dmul_rd(weight, v));
        double delta = Upper ? __dsub_ru(v, pivot) : __dsub_rd(v, pivot);
        double p = ((delta >= 0) == Upper) ? hi[k] : lo[k];
        sum = Upper ? __dadd_ru(sum, __dmul_ru(p, delta)) : __dadd_rd(sum, __dmul_rd(p, delta));
    }
    result[a] = Upper ? fmin(sum, entrywise) : fmax(sum, entrywise);
}

// flags bit 0: fixed (1=fixed to v_fixed[s]); bit 1: clamped to 1.0 upper prob
__global__ void bellman_state_update(int N, int is_max, int clamp_one,
                                         const int* __restrict__ state_act_ptr,
                                         const uint8_t* __restrict__ flags,
                                         const double* __restrict__ v_fixed,
                                         const double* __restrict__ q_in,
                                         const double* __restrict__ v_prev,
                                         double* __restrict__ v_out,
                                         double* __restrict__ blk_rel_diff) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    double rel = 0.0;
    if (s < N) {
        double nv;
        if (flags[s] & 1) {
            nv = v_fixed[s];
        } else {
            int abeg = state_act_ptr[s], aend = state_act_ptr[s + 1];
            nv = q_in[abeg];
            if (is_max) {
                for (int a = abeg + 1; a < aend; ++a) nv = fmax(nv, q_in[a]);
            } else {
                for (int a = abeg + 1; a < aend; ++a) nv = fmin(nv, q_in[a]);
            }
            if (clamp_one && nv > 1.0) nv = 1.0;
        }
        v_out[s] = nv;
        double diff = fabs(nv - v_prev[s]);
        double denom = fmax(1.0, fabs(nv));
        rel = diff / denom;
    }
    double bm = block_max(rel);
    if (threadIdx.x == 0) blk_rel_diff[blockIdx.x] = bm;
}

__global__ void bellman_state_ovi_check(int N, int is_max, int clamp_one,
                                            const int* __restrict__ state_act_ptr,
                                            const uint8_t* __restrict__ flags,
                                            const double* __restrict__ v_fixed,
                                            const double* __restrict__ q_in,
                                            const double* __restrict__ u_prev,
                                            double* __restrict__ u_next,
                                            int* __restrict__ blk_viol, bool repair_local = false) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int viol = 0;
    if (s < N) {
        double nv;
        if (flags[s] & 1) {
            nv = v_fixed[s];
        } else {
            int abeg = state_act_ptr[s], aend = state_act_ptr[s + 1];
            nv = q_in[abeg];
            if (repair_local) {
                for (int a = abeg; a < aend; ++a) {
                    if (!isfinite(q_in[a])) viol = 1;
                }
            }
            if (is_max) {
                for (int a = abeg + 1; a < aend; ++a) nv = fmax(nv, q_in[a]);
            } else {
                for (int a = abeg + 1; a < aend; ++a) nv = fmin(nv, q_in[a]);
            }
            if (clamp_one && nv > 1.0) nv = 1.0;
        }
        if (!(isfinite(u_prev[s]) && u_prev[s] >= 0 && isfinite(nv) && nv <= u_prev[s])) viol = 1;
        u_next[s] = repair_local ? fmax(nv, u_prev[s]) : nv;
    }
    int bs = block_sum_int(viol);
    if (threadIdx.x == 0) blk_viol[blockIdx.x] = bs;
}

__global__ void init_ovi_candidate(int N, double rel_eps, double abs_eps, int clamp_one,
                                       const uint8_t* __restrict__ flags,
                                       const double* __restrict__ v_fixed,
                                       const double* __restrict__ l_vec,
                                       double* __restrict__ u_vec) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < N) {
        if (flags[s] & 1) {
            u_vec[s] = v_fixed[s];
        } else {
            double fac = __dadd_ru(1.0, rel_eps);
            double u = __dadd_ru(__dmul_ru(l_vec[s], fac), abs_eps);
            if (clamp_one && u > 1.0) u = 1.0;
            u_vec[s] = u;
        }
    }
}

__global__ void gap_reduce_max(int N, const double* __restrict__ l_vec, const double* __restrict__ u_vec,
                               double* __restrict__ blk_max) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    double g = 0.0;
    if (s < N) {
        double diff = u_vec[s] - l_vec[s];
        double denom = fmax(1.0, fabs(u_vec[s]));
        g = diff / denom;
    }
    double bm = block_max(g);
    if (threadIdx.x == 0) blk_max[blockIdx.x] = bm;
}

} // namespace gpu

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__));    \
        }                                                                                         \
    } while (0)

namespace {

using namespace qvbs;

inline uint64_t hash_state(const int32_t* st, uint32_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(n) * 0xbf58476d1ce4e5b9ULL);
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint32_t>(st[i]);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h ^ (h >> 31);
}

struct ExploredSystem {
    int N = 0;              // total reachable states (including optional ESC at N-1)
    int N_model = 0;        // reachable non-ESC states
    int M_act = 0;          // total state-action pairs
    int nnz = 0;
    bool has_esc = false;
    int esc_id = -1;
    std::vector<int> init_ids;
    std::vector<uint8_t> is_goal;
    std::vector<uint8_t> is_safe;
    std::vector<double> state_rew_lo;
    std::vector<double> state_rew_hi;

    std::vector<uint8_t> unit_mass;
    std::vector<int> state_act_ptr; // N + 1
    std::vector<int> act_row_ptr;   // M_act + 1
    std::vector<int> col_idx;       // nnz
    std::vector<double> val_lo;     // nnz (probabilities for DTMC/MDP, raw rates for CTMC)
    std::vector<double> val_hi;     // nnz
    std::vector<double> act_rew_lo; // M_act (edge rew for DTMC/MDP, raw rate-weighted edge rew for CTMC)
    std::vector<double> act_rew_hi;
};

ExploredSystem explore_qir(const QIRModel& m, int64_t max_states, bool full_exploration,
                           std::vector<int32_t>* valuations=nullptr) {
    const uint32_t n_vars = m.n_vars;
    const uint32_t n_aut = m.n_automata;

    // Pre-index edges by (aut_idx, act_id == -1 ? 0 : act_id + 1, src_loc)
    int max_act_id = -1;
    for (const auto& e : m.edges) max_act_id = std::max(max_act_id, e.act_id);
    int n_acts_plus1 = max_act_id + 2; // 0 = silent, >=1 = act_id + 1

    struct Bucket {
        std::vector<int> fallback;
        // Values sharing a key hash may collide. The complete guard is rechecked below.
        std::map<std::vector<int>, std::unordered_map<uint64_t, std::vector<int>>> keyed;
    };
    std::vector<std::map<int, Bucket>> buckets(static_cast<size_t>(n_aut) * n_acts_plus1);
    for (size_t eid = 0; eid < m.edges.size(); ++eid) {
        const auto& e = m.edges[eid];
        auto& bucket = buckets[e.aut_idx * n_acts_plus1 + e.act_id + 1][e.src_loc];
        if (e.guard_key.empty()) {
            bucket.fallback.push_back(eid);
        } else {
            std::vector<int> vars;
            uint64_t h = 0;
            for (auto [var, value] : e.guard_key) {
                vars.push_back(var);
                h = h * 1000003 + static_cast<uint32_t>(value);
            }
            bucket.keyed[vars][h].push_back(eid);
        }
    }
    auto candidates = [&](int ai, int act, int loc, const std::vector<int32_t>& st, auto visit) {
        const auto& locations = buckets[ai * n_acts_plus1 + act + 1];
        auto it = locations.find(loc);
        if (it == locations.end()) return;
        for (int eid : it->second.fallback) visit(eid);
        for (const auto& [vars, edges] : it->second.keyed) {
            uint64_t h = 0;
            for (int var : vars) h = h * 1000003 + static_cast<uint32_t>(st[var]);
            auto match = edges.find(h);
            if (match != edges.end()) for (int eid : match->second) visit(eid);
        }
    };

    // Flat state arena + open addressing hash table
    std::vector<int32_t> state_arena;
    state_arena.reserve(static_cast<size_t>(1 << 16) * n_vars);
    std::vector<int32_t> ht(1 << 17, -1);
    std::vector<uint64_t> state_hashes;
    state_hashes.reserve(1 << 16);
    int num_states = 0;

    auto rehash = [&]() {
        size_t new_cap = ht.size() * 2;
        std::vector<int32_t> nht(new_cap, -1);
        size_t mask = new_cap - 1;
        for (int sid = 0; sid < num_states; ++sid) {
            size_t slot = static_cast<size_t>(state_hashes[sid]) & mask;
            while (nht[slot] != -1) slot = (slot + 1) & mask;
            nht[slot] = sid;
        }
        ht.swap(nht);
    };

    auto get_or_insert = [&](const int32_t* st, bool& out_oob) -> int {
        if (m.use_var_bounds) {
            for (uint32_t vi = 0; vi < n_vars; ++vi) {
                if (m.vars[vi].is_bounded) {
                    if (st[vi] < m.vars[vi].lo || st[vi] > m.vars[vi].hi) {
                        out_oob = true;
                        return -2;
                    }
                }
            }
        }
        out_oob = false;
        uint64_t h = hash_state(st, n_vars);
        if (static_cast<size_t>(num_states + 1) * 10ULL >= ht.size() * 6ULL) rehash();
        size_t mask = ht.size() - 1;
        size_t slot = static_cast<size_t>(h) & mask;
        while (ht[slot] != -1) {
            int sid = ht[slot];
            if (state_hashes[sid] == h &&
                std::memcmp(state_arena.data() + static_cast<size_t>(sid) * n_vars, st, static_cast<size_t>(n_vars) * 4) == 0) {
                return sid;
            }
            slot = (slot + 1) & mask;
        }
        if (num_states >= max_states) {
            throw std::runtime_error("Exceeded max_states limit during exploration");
        }
        int new_id = num_states++;
        state_arena.insert(state_arena.end(), st, st + n_vars);
        state_hashes.push_back(h);
        ht[slot] = new_id;
        return new_id;
    };

    ExploredSystem sys;
    for (uint32_t ii = 0; ii < m.n_init; ++ii) {
        bool oob = false;
        int sid = get_or_insert(m.init_states.data() + static_cast<size_t>(ii) * n_vars, oob);
        sys.init_ids.push_back(sid);
    }

    // ESC placeholder transitions appended at end if triggered
    std::vector<std::pair<int, int>> esc_edges; // (act_or_row_idx? no, handled cleanly with temporary ESC placeholder col=-99)
    bool triggered_esc = false;

    std::vector<int32_t> cur_st(n_vars), base_st(n_vars), next_st(n_vars);
    struct RawTrans { int target; double lo; double hi; };
    std::vector<RawTrans> ctmc_acc;
    std::vector<RawTrans> action_trans;
    std::vector<std::vector<int>> sync_cand_edges(n_aut);
    std::vector<int> chosen_edges(n_aut);
    std::vector<int> chosen_dests(n_aut);
    std::vector<int> part_auts;

    sys.state_act_ptr.push_back(0);
    sys.act_row_ptr.push_back(0);

    for (int sid = 0; sid < num_states; ++sid) {
        std::memcpy(cur_st.data(), state_arena.data() + static_cast<size_t>(sid) * n_vars, static_cast<size_t>(n_vars) * 4);

        uint8_t goal_b = eval_bool(m, m.goal_bc, cur_st.data()) ? 1 : 0;
        uint8_t safe_b = eval_bool(m, m.safe_bc, cur_st.data()) ? 1 : 0;
        ExactInterval sr_iv = eval_bc(m, m.state_rew_bc, cur_st.data());
        sys.is_goal.push_back(goal_b);
        sys.is_safe.push_back(safe_b);
        sys.state_rew_lo.push_back(sr_iv.lo);
        sys.state_rew_hi.push_back(sr_iv.hi);

        const bool probability = m.prop_kind == PROP_PROB_UNBOUNDED ||
            m.prop_kind == PROP_PROB_STEP_BOUNDED || m.prop_kind == PROP_PROB_TIME_BOUNDED;
        const bool absorb = !full_exploration && ((probability && !safe_b) ||
            (goal_b && (m.prop_kind == PROP_EXP_REACH || m.prop_kind == PROP_EXP_CUM_TIME ||
                (probability && !(m.prop_kind == PROP_PROB_TIME_BOUNDED && m.has_time_lower)))));
        ctmc_acc.clear();
        double ctmc_erew_lo = 0.0, ctmc_erew_hi = 0.0;

        auto emit_dest_tuple = [&](int k_edges, const int* eids, ExactInterval rate_prod) {
            action_trans.clear();
            ExactInterval action_erew{0.0, 0.0};

            // Enumerate Cartesian product of destinations across the k_edges edges
            auto rec_dest = [&](auto&& self, int pos, ExactInterval prob_acc, ExactInterval erew_acc) -> void {
                if (prob_acc.hi <= 0.0) return;
                if (pos == k_edges) {
                    ExactInterval w = m.model_type == MODEL_CTMC ? interval_mul(rate_prod, prob_acc) : prob_acc;
                    if (w.hi <= 0.0) return;
                    // Apply batches across participating destinations cleanly by index
                    // Collect max batch count; usually 1 batch across all dests
                    size_t max_b = 0;
                    for (int p = 0; p < k_edges; ++p) {
                        max_b = std::max(max_b, m.edges[eids[p]].dests[chosen_dests[p]].batches.size());
                    }
                    std::memcpy(next_st.data(), cur_st.data(), static_cast<size_t>(n_vars) * 4);
                    for (size_t b = 0; b < max_b; ++b) {
                        std::memcpy(base_st.data(), next_st.data(), static_cast<size_t>(n_vars) * 4);
                        for (int p = 0; p < k_edges; ++p) {
                            const auto& ds = m.edges[eids[p]].dests[chosen_dests[p]];
                            if (b < ds.batches.size()) {
                                for (const auto& asg : ds.batches[b]) {
                                    next_st[asg.var_id] = static_cast<int32_t>(eval_int(m, asg.val, base_st.data()));
                                }
                            }
                        }
                    }
                    bool oob = false;
                    int tgt = get_or_insert(next_st.data(), oob);
                    if (oob) { triggered_esc = true; tgt = -99; }

                    if (m.model_type == MODEL_CTMC) {
                        if (w.hi > 0.0) {
                            ctmc_acc.push_back({tgt, w.lo, w.hi});
                            ExactInterval er = interval_mul(w, erew_acc);
                            { RoundingGuard g(FE_DOWNWARD); ctmc_erew_lo = add_rd(ctmc_erew_lo, er.lo); }
                            { RoundingGuard g(FE_UPWARD); ctmc_erew_hi = add_ru(ctmc_erew_hi, er.hi); }
                        }
                    } else {
                        if (prob_acc.hi > 0.0) {
                            action_trans.push_back({tgt, prob_acc.lo, prob_acc.hi});
                            ExactInterval er = interval_mul(prob_acc, erew_acc);
                            action_erew = interval_add(action_erew, er);
                        }
                    }
                    return;
                }
                const auto& edge = m.edges[eids[pos]];
                for (size_t di = 0; di < edge.dests.size(); ++di) {
                    chosen_dests[pos] = static_cast<int>(di);
                    ExactInterval dp = eval_bc(m, edge.dests[di].prob, cur_st.data());
                    if (dp.hi <= 0.0) continue;
                    ExactInterval der = eval_bc(m, edge.dests[di].erew, cur_st.data());
                    self(self, pos + 1, interval_mul(prob_acc, dp), interval_add(erew_acc, der));
                }
            };
            rec_dest(rec_dest, 0, {1.0, 1.0}, {0.0, 0.0});

            if (m.model_type != MODEL_CTMC && !action_trans.empty()) {
                // Sort & merge duplicate columns inside this action
                std::sort(action_trans.begin(), action_trans.end(),
                          [](const RawTrans& a, const RawTrans& b) { return a.target < b.target; });
                for (size_t i = 0; i < action_trans.size();) {
                    int col = action_trans[i].target;
                    double lo = action_trans[i].lo, hi = action_trans[i].hi;
                    size_t j = i + 1;
                    while (j < action_trans.size() && action_trans[j].target == col) {
                        { RoundingGuard g(FE_DOWNWARD); lo = add_rd(lo, action_trans[j].lo); }
                        { RoundingGuard g(FE_UPWARD); hi = add_ru(hi, action_trans[j].hi); }
                        ++j;
                    }
                    sys.col_idx.push_back(col);
                    sys.val_lo.push_back(lo);
                    sys.val_hi.push_back(hi);
                    i = j;
                }
                bool normalized = std::all_of(eids, eids + k_edges,
                    [&](int eid) { return m.edges[eid].unit_mass; });
                sys.unit_mass.push_back(normalized);
                sys.act_rew_lo.push_back(action_erew.lo);
                sys.act_rew_hi.push_back(action_erew.hi);
                sys.act_row_ptr.push_back(static_cast<int>(sys.col_idx.size()));
                sys.M_act++;
            }
        };

        auto rate_of = [&](const EdgeSpec& edge) {
            if (m.model_type != MODEL_CTMC) return ExactInterval{1.,1.};
            auto rate=eval_bc(m,edge.rate,cur_st.data());
            if ((m.prop_kind==PROP_STEADY || m.prop_kind==PROP_KILLED_PREFIX) &&
                (!(rate.lo>=0.) || !std::isfinite(rate.hi)))
                throw std::runtime_error("invalid CTMC rate enclosure");
            return rate;
        };

        // 1. Silent edges across all automata
        for (uint32_t ai = 0; !absorb && ai < n_aut; ++ai) {
            int loc_vi = m.aut_loc_var[ai];
            int32_t cur_loc = (loc_vi >= 0) ? cur_st[loc_vi] : 0;
            candidates(ai, -1, cur_loc, cur_st, [&](int eid) {
                const auto& e = m.edges[eid];
                if (!eval_bool(m, e.guard, cur_st.data())) return;
                ExactInterval r = rate_of(e);
                if (m.model_type == MODEL_CTMC && r.hi <= 0.0) return;
                chosen_edges[0] = eid;
                emit_dest_tuple(1, chosen_edges.data(), r);
            });
        }

        // 2. Synchronized action rules
        for (uint32_t si = 0; !absorb && si < m.n_syncs; ++si) {
            part_auts.clear();
            bool ok = true;
            for (uint32_t ai = 0; ai < n_aut; ++ai) {
                int32_t act = m.syncs[static_cast<size_t>(si) * n_aut + ai];
                if (act < 0) continue;
                int loc_vi = m.aut_loc_var[ai];
                int32_t cur_loc = (loc_vi >= 0) ? cur_st[loc_vi] : 0;
                auto& cands = sync_cand_edges[part_auts.size()];
                cands.clear();
                candidates(ai, act, cur_loc, cur_st, [&](int eid) {
                    const auto& e = m.edges[eid];
                    if (eval_bool(m, e.guard, cur_st.data())) {
                        cands.push_back(eid);
                    }
                });
                if (cands.empty()) { ok = false; break; }
                part_auts.push_back(static_cast<int>(ai));
            }
            if (!ok || part_auts.empty()) continue;

            int k_p = static_cast<int>(part_auts.size());
            auto rec_edge = [&](auto&& self, int pos, ExactInterval rate_acc) -> void {
                if (pos == k_p) {
                    if (m.model_type == MODEL_CTMC && rate_acc.hi <= 0.0) return;
                    emit_dest_tuple(k_p, chosen_edges.data(), rate_acc);
                    return;
                }
                for (int eid : sync_cand_edges[pos]) {
                    chosen_edges[pos] = eid;
                    ExactInterval r = rate_of(m.edges[eid]);
                    self(self, pos + 1, interval_mul(rate_acc, r));
                }
            };
            rec_edge(rec_edge, 0, {1.0, 1.0});
        }

        if (m.model_type == MODEL_CTMC) {
            std::sort(ctmc_acc.begin(), ctmc_acc.end(),
                      [](const RawTrans& a, const RawTrans& b) { return a.target < b.target; });
            for (size_t i = 0; i < ctmc_acc.size();) {
                int col = ctmc_acc[i].target;
                double lo = ctmc_acc[i].lo, hi = ctmc_acc[i].hi;
                size_t j = i + 1;
                while (j < ctmc_acc.size() && ctmc_acc[j].target == col) {
                    { RoundingGuard g(FE_DOWNWARD); lo = add_rd(lo, ctmc_acc[j].lo); }
                    { RoundingGuard g(FE_UPWARD); hi = add_ru(hi, ctmc_acc[j].hi); }
                    ++j;
                }
                sys.col_idx.push_back(col);
                sys.val_lo.push_back(lo);
                sys.val_hi.push_back(hi);
                i = j;
            }
            sys.unit_mass.push_back(false);
            sys.act_rew_lo.push_back(ctmc_erew_lo);
            sys.act_rew_hi.push_back(ctmc_erew_hi);
            sys.act_row_ptr.push_back(static_cast<int>(sys.col_idx.size()));
            sys.M_act++;
        } else {
            // DTMC/MDP deadlock self-loop if no action enabled
            if (static_cast<int>(sys.act_row_ptr.size()) - 1 == sys.state_act_ptr.back()) {
                sys.unit_mass.push_back(true);
                sys.col_idx.push_back(sid);
                sys.val_lo.push_back(1.0);
                sys.val_hi.push_back(1.0);
                sys.act_rew_lo.push_back(0.0);
                sys.act_rew_hi.push_back(0.0);
                sys.act_row_ptr.push_back(static_cast<int>(sys.col_idx.size()));
                sys.M_act++;
            }
        }
        sys.state_act_ptr.push_back(sys.M_act);
    }

    sys.N_model = num_states;
    if (triggered_esc) {
        sys.unit_mass.push_back(m.model_type != MODEL_CTMC);
        int eid = num_states;
        sys.has_esc = true;
        sys.esc_id = eid;
        sys.is_goal.push_back(0);
        sys.is_safe.push_back(1);
        sys.state_rew_lo.push_back(0.0);
        sys.state_rew_hi.push_back(0.0);
        for (int& c : sys.col_idx) if (c == -99) c = eid;
        if (m.model_type != MODEL_CTMC) {
            sys.col_idx.push_back(eid);
            sys.val_lo.push_back(1.0);
            sys.val_hi.push_back(1.0);
            sys.act_rew_lo.push_back(0.0);
            sys.act_rew_hi.push_back(0.0);
        } else {
            sys.act_rew_lo.push_back(0.0);
            sys.act_rew_hi.push_back(0.0);
        }
        sys.act_row_ptr.push_back(static_cast<int>(sys.col_idx.size()));
        sys.M_act++;
        sys.state_act_ptr.push_back(sys.M_act);
        num_states++;
    }
    if (valuations) valuations->swap(state_arena);
    sys.N = num_states;
    sys.nnz = static_cast<int>(sys.col_idx.size());
    return sys;
}

// =========================================================================
// Graph Attractors & Iterative Tarjan MEC Quotient (zero stack recursion)
// =========================================================================

struct ReverseGraph {
    std::vector<int> rev_ptr; // N + 1
    std::vector<int> rev_act; // M_nnz (source action id)
    std::vector<int> act_owner; // M_act -> source state
};

ReverseGraph build_reverse_graph(int N, int M_act,
                                 const std::vector<int>& state_act_ptr,
                                 const std::vector<int>& act_row_ptr,
                                 const std::vector<int>& col_idx) {
    ReverseGraph rg;
    rg.act_owner.resize(M_act);
    for (int s = 0; s < N; ++s) {
        for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) rg.act_owner[a] = s;
    }
    int nnz = static_cast<int>(col_idx.size());
    std::vector<int> counts(N + 1, 0);
    for (int p = 0; p < nnz; ++p) counts[col_idx[p] + 1]++;
    for (int s = 0; s < N; ++s) counts[s + 1] += counts[s];
    rg.rev_ptr = counts;
    rg.rev_act.resize(nnz);
    std::vector<int> cur = counts;
    for (int a = 0; a < M_act; ++a) {
        for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
            int tgt = col_idx[p];
            rg.rev_act[cur[tgt]++] = a;
        }
    }
    return rg;
}

// Compute Prob0E/Prob0A and Prob1E/Prob1A for reachability `safe U goal`.
void compute_reach_sets(int N, int M_act, bool is_max,
                        const std::vector<int>& state_act_ptr,
                        const std::vector<int>& act_row_ptr,
                        const std::vector<int>& col_idx,
                        const std::vector<uint8_t>& is_goal,
                        const std::vector<uint8_t>& is_safe,
                        const ReverseGraph& rg,
                        std::vector<uint8_t>& in_yes,
                        std::vector<uint8_t>& in_no) {
    in_yes.assign(N, 0);
    in_no.assign(N, 0);
    std::vector<int> q;
    q.reserve(N);

    if (is_max) {
        // Under exists: S_can = backward reachable from goal via safe
        std::vector<uint8_t> can(N, 0);
        for (int s = 0; s < N; ++s) {
            if (is_goal[s]) { can[s] = 1; in_yes[s] = 1; q.push_back(s); }
        }
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head];
            for (int p = rg.rev_ptr[u]; p < rg.rev_ptr[u + 1]; ++p) {
                int s = rg.act_owner[rg.rev_act[p]];
                if (!can[s] && is_safe[s]) {
                    can[s] = 1;
                    q.push_back(s);
                }
            }
        }
        for (int s = 0; s < N; ++s) {
            if (!can[s]) in_no[s] = 1;
        }
    } else {
        // Under Pmin: Prob0E^c = all actions must have >= 1 branch reaching R (starting from goal)
        // Compute iteratively using out-degree / witness count per action!
        std::vector<uint8_t> in_R(N, 0);
        std::vector<uint8_t> act_ok(M_act, 0);
        std::vector<int> rem_acts(N, 0);
        for (int s = 0; s < N; ++s) rem_acts[s] = state_act_ptr[s + 1] - state_act_ptr[s];
        for (int s = 0; s < N; ++s) {
            if (is_goal[s]) { in_R[s] = 1; q.push_back(s); }
        }
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head];
            for (int p = rg.rev_ptr[u]; p < rg.rev_ptr[u + 1]; ++p) {
                int a = rg.rev_act[p];
                if (act_ok[a]) continue;
                int s = rg.act_owner[a];
                if (!is_safe[s] || in_R[s]) continue;
                act_ok[a] = 1;
                if (--rem_acts[s] == 0) {
                    in_R[s] = 1;
                    q.push_back(s);
                }
            }
        }
        for (int s = 0; s < N; ++s) {
            if (!in_R[s]) in_no[s] = 1;
        }
        // Prob1A: complement of backward-exists from in_no avoiding goal
        q.clear();
        std::vector<uint8_t> can_bad(N, 0);
        for (int s = 0; s < N; ++s) {
            if (in_no[s]) { can_bad[s] = 1; q.push_back(s); }
        }
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head];
            for (int p = rg.rev_ptr[u]; p < rg.rev_ptr[u + 1]; ++p) {
                int s = rg.act_owner[rg.rev_act[p]];
                if (!is_goal[s] && !can_bad[s]) {
                    can_bad[s] = 1;
                    q.push_back(s);
                }
            }
        }
        for (int s = 0; s < N; ++s) {
            if (!can_bad[s]) in_yes[s] = 1;
        }
    }
}

// Compute exact Prob1 for expected-reward finiteness (`is_min_rew`: exists policy with Prob1 -> Prob1E;
// `is_max_rew`: all policies have Prob1 -> Prob1A).
std::vector<uint8_t> compute_prob1_for_exp(int N, int M_act, bool is_max_rew,
                                           const std::vector<int>& state_act_ptr,
                                           const std::vector<int>& act_row_ptr,
                                           const std::vector<int>& col_idx,
                                           const std::vector<uint8_t>& is_goal,
                                           const ReverseGraph& rg) {
    if (is_max_rew) {
        // Emax: need ALL policies to reach goal w.p. 1 -> Prob1A (from `true U goal`)
        std::vector<uint8_t> yes, no, all_safe(N, 1);
        compute_reach_sets(N, M_act, false, state_act_ptr, act_row_ptr, col_idx, is_goal, all_safe, rg, yes, no);
        return yes;
    }
    // Emin: Prob1E = standard largest set remaining when stripping actions that reach Prob0A!
    // Simple outer fixpoint over S_rem = R (initialized to all):
    // First remove states not reaching goal at all, then check actions whose support stays inside S_rem -> keep backward reaching goal inside S_rem
    std::vector<uint8_t> yes(N, 1), act_in(M_act, 1);
    std::vector<uint8_t> reached(N, 0);
    std::vector<int> q;
    while (true) {
        std::fill(reached.begin(), reached.end(), 0);
        q.clear();
        for (int s = 0; s < N; ++s) if (is_goal[s]) { reached[s] = 1; q.push_back(s); }
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head];
            for (int p = rg.rev_ptr[u]; p < rg.rev_ptr[u + 1]; ++p) {
                int a = rg.rev_act[p];
                if (!act_in[a]) continue;
                int s = rg.act_owner[a];
                if (yes[s] && !reached[s]) { reached[s] = 1; q.push_back(s); }
            }
        }
        bool changed = false;
        for (int s = 0; s < N; ++s) {
            if (yes[s] && !reached[s]) { yes[s] = 0; changed = true; }
        }
        if (!changed) break;
        for (int a = 0; a < M_act; ++a) {
            if (!act_in[a]) continue;
            for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                if (!yes[col_idx[p]]) { act_in[a] = 0; changed = true; break; }
            }
        }
        // Check if any non-goal yes-state lost all actions
        for (int s = 0; s < N; ++s) {
            if (yes[s] && !is_goal[s]) {
                bool any = false;
                for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) if (act_in[a]) { any = true; break; }
                if (!any) { yes[s] = 0; changed = true; }
            }
        }
        if (!changed) break;
    }
    return yes;
}

// Collapse all nontrivial MECs inside S_unc = !(in_yes | in_no) for MDP Pmax
// (or DTMC BSCCs if any) so Interval Iteration converges strictly on 100% of models!
struct MDPProblem {
    int N = 0;
    int M_act = 0;
    int nnz = 0;
    std::vector<int> map_state; // original sid -> compressed state id (or -1 if unmapped)
    std::vector<uint8_t> unit_mass;
    std::vector<int> state_act_ptr;
    std::vector<int> act_row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val_lo;
    std::vector<double> val_hi;
    std::vector<double> act_rew_lo;
    std::vector<double> act_rew_hi;
    std::vector<uint8_t> flags;
    std::vector<double> v_fixed;
};

MDPProblem collapse_mecs_and_build_mdp(int N, int M_act, bool collapse_mecs,
                                       const std::vector<int>& state_act_ptr,
                                       const std::vector<int>& act_row_ptr,
                                       const std::vector<int>& col_idx,
                                       const std::vector<double>& val_lo,
                                       const std::vector<double>& val_hi,
                                       const std::vector<uint8_t>& unit_mass,
                                       const std::vector<uint8_t>& in_yes,
                                       const std::vector<uint8_t>& in_no) {
    std::vector<int> rep(N);
    std::iota(rep.begin(), rep.end(), 0);
    std::vector<uint8_t> is_mec_action_dropped(M_act, 0);

    if (collapse_mecs) {
        // Compute Maximal End Components inside S_unc = !(in_yes || in_no)
        std::vector<uint8_t> active_s(N, 0);
        std::vector<uint8_t> active_a(M_act, 0);
        int unc_cnt = 0;
        for (int s = 0; s < N; ++s) {
            if (!in_yes[s] && !in_no[s]) {
                active_s[s] = 1;
                unc_cnt++;
            }
        }
        if (unc_cnt > 0) {
            for (int s = 0; s < N; ++s) {
                if (!active_s[s]) continue;
                for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) {
                    bool stays = true;
                    for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                        if (!active_s[col_idx[p]]) { stays = false; break; }
                    }
                    active_a[a] = stays ? 1 : 0;
                }
            }
            // Iterative MEC refinement using non-recursive Tarjan SCC
            std::vector<int> disc(N, -1), low(N, -1), comp(N, -1);
            std::vector<uint8_t> on_stk(N, 0);
            std::vector<int> stk;
            stk.reserve(unc_cnt);
            struct Frame { int u; int a; int p; };
            std::vector<Frame> dfs;
            dfs.reserve(unc_cnt);

            while (true) {
                int timer = 0, ncomp = 0;
                std::fill(disc.begin(), disc.end(), -1);
                std::fill(comp.begin(), comp.end(), -1);
                std::fill(on_stk.begin(), on_stk.end(), 0);
                stk.clear();

                for (int root = 0; root < N; ++root) {
                    if (!active_s[root] || disc[root] != -1) continue;
                    disc[root] = low[root] = timer++;
                    stk.push_back(root);
                    on_stk[root] = 1;
                    int a0 = state_act_ptr[root];
                    while (a0 < state_act_ptr[root + 1] && !active_a[a0]) ++a0;
                    int p0 = (a0 < state_act_ptr[root + 1]) ? act_row_ptr[a0] : 0;
                    dfs.push_back({root, a0, p0});

                    while (!dfs.empty()) {
                        Frame& fr = dfs.back();
                        int u = fr.u;
                        if (fr.a >= state_act_ptr[u + 1]) {
                            if (low[u] == disc[u]) {
                                while (true) {
                                    int w = stk.back(); stk.pop_back();
                                    on_stk[w] = 0;
                                    comp[w] = ncomp;
                                    if (w == u) break;
                                }
                                ncomp++;
                            }
                            dfs.pop_back();
                            if (!dfs.empty()) {
                                int par = dfs.back().u;
                                low[par] = std::min(low[par], low[u]);
                            }
                            continue;
                        }
                        int a = fr.a;
                        if (fr.p >= act_row_ptr[a + 1]) {
                            int na = a + 1;
                            while (na < state_act_ptr[u + 1] && !active_a[na]) ++na;
                            fr.a = na;
                            fr.p = (na < state_act_ptr[u + 1]) ? act_row_ptr[na] : 0;
                            continue;
                        }
                        int v = col_idx[fr.p++];
                        if (!active_s[v]) continue;
                        if (disc[v] == -1) {
                            disc[v] = low[v] = timer++;
                            stk.push_back(v);
                            on_stk[v] = 1;
                            int va = state_act_ptr[v];
                            while (va < state_act_ptr[v + 1] && !active_a[va]) ++va;
                            int vp = (va < state_act_ptr[v + 1]) ? act_row_ptr[va] : 0;
                            dfs.push_back({v, va, vp});
                        } else if (on_stk[v]) {
                            low[u] = std::min(low[u], disc[v]);
                        }
                    }
                }

                // Check each SCC for outgoing active_a edges; remove actions leaving their SCC
                bool removed = false;
                for (int s = 0; s < N; ++s) {
                    if (!active_s[s]) continue;
                    int cs = comp[s];
                    bool has_any = false;
                    for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) {
                        if (!active_a[a]) continue;
                        bool same_scc = true;
                        for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                            if (comp[col_idx[p]] != cs) { same_scc = false; break; }
                        }
                        if (!same_scc) { active_a[a] = 0; removed = true; }
                        else has_any = true;
                    }
                    if (!has_any) { active_s[s] = 0; removed = true; }
                }
                if (!removed) {
                    // Remaining components `comp[s] >= 0` with `active_s[s] == 1` are exact MECs!
                    std::vector<int> comp_rep(ncomp, -1);
                    std::vector<int> comp_sz(ncomp, 0);
                    for (int s = 0; s < N; ++s) {
                        if (active_s[s] && comp[s] >= 0) {
                            int c = comp[s];
                            if (comp_rep[c] == -1) comp_rep[c] = s;
                            comp_sz[c]++;
                        }
                    }
                    for (int s = 0; s < N; ++s) {
                        if (active_s[s] && comp[s] >= 0) {
                            rep[s] = comp_rep[comp[s]];
                        }
                    }
                    for (int s = 0; s < N; ++s) {
                        if (active_s[s] && comp[s] >= 0) {
                            for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) {
                                // Drop internal MEC actions!
                                if (active_a[a]) is_mec_action_dropped[a] = 1;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    // Build compressed MDP with canonical representatives `rep[s]`
    MDPProblem out;
    out.map_state.assign(N, -1);
    std::vector<int> rep_members;
    for (int s = 0; s < N; ++s) {
        if (rep[s] == s) {
            out.map_state[s] = out.N++;
        }
    }
    for (int s = 0; s < N; ++s) out.map_state[s] = out.map_state[rep[s]];

    // Group original states belonging to each compressed node
    std::vector<std::vector<int>> groups(out.N);
    for (int s = 0; s < N; ++s) groups[out.map_state[s]].push_back(s);

    out.flags.assign(out.N, 0);
    out.v_fixed.assign(out.N, 0.0);
    out.state_act_ptr.push_back(0);
    out.act_row_ptr.push_back(0);

    for (int cs = 0; cs < out.N; ++cs) {
        int s0 = groups[cs][0];
        if (in_yes[s0]) {
            out.flags[cs] = 1;
            out.v_fixed[cs] = 1.0;
        } else if (in_no[s0]) {
            out.flags[cs] = 1;
            out.v_fixed[cs] = 0.0;
        }
        if (out.flags[cs] & 1) {
            out.unit_mass.push_back(true);
            out.col_idx.push_back(cs);
            out.val_lo.push_back(1.0);
            out.val_hi.push_back(1.0);
            out.act_rew_lo.push_back(0.0);
            out.act_rew_hi.push_back(0.0);
            out.act_row_ptr.push_back(static_cast<int>(out.col_idx.size()));
            out.M_act++;
            out.state_act_ptr.push_back(out.M_act);
            continue;
        }
        int added = 0;
        for (int orig_s : groups[cs]) {
            for (int a = state_act_ptr[orig_s]; a < state_act_ptr[orig_s + 1]; ++a) {
                if (is_mec_action_dropped[a]) continue;
                // Remap columns through out.map_state & merge duplicates
                std::vector<std::pair<int, std::pair<double, double>>> cols;
                for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                    cols.push_back({out.map_state[col_idx[p]], {val_lo[p], val_hi[p]}});
                }
                std::sort(cols.begin(), cols.end(), [](auto& x, auto& y) { return x.first < y.first; });
                for (size_t i = 0; i < cols.size();) {
                    int c = cols[i].first;
                    double lo = cols[i].second.first, hi = cols[i].second.second;
                    size_t j = i + 1;
                    while (j < cols.size() && cols[j].first == c) {
                        { RoundingGuard g(FE_DOWNWARD); lo = add_rd(lo, cols[j].second.first); }
                        { RoundingGuard g(FE_UPWARD); hi = add_ru(hi, cols[j].second.second); }
                        ++j;
                    }
                    out.col_idx.push_back(c);
                    out.val_lo.push_back(lo);
                    out.val_hi.push_back(hi);
                    i = j;
                }
                out.unit_mass.push_back(unit_mass[a]);
                out.act_rew_lo.push_back(0.0);
                out.act_rew_hi.push_back(0.0);
                out.act_row_ptr.push_back(static_cast<int>(out.col_idx.size()));
                out.M_act++;
                added++;
            }
        }
        if (added == 0) {
            out.flags[cs] = 1;
            out.v_fixed[cs] = 0.0;
            out.unit_mass.push_back(true);
            out.col_idx.push_back(cs);
            out.val_lo.push_back(1.0);
            out.val_hi.push_back(1.0);
            out.act_rew_lo.push_back(0.0);
            out.act_rew_hi.push_back(0.0);
            out.act_row_ptr.push_back(static_cast<int>(out.col_idx.size()));
            out.M_act++;
        }
        out.state_act_ptr.push_back(out.M_act);
    }
    out.nnz = static_cast<int>(out.col_idx.size());
    return out;
}

// =========================================================================
// GPU Solvers (CTMC Uniformization, Interval Iteration, OVI Certificate)
// =========================================================================

struct SolveOutput {
    int states = 0;
    int transitions = 0;
    int actions = 0;
    double L = 0.0;
    double U = 0.0;
    double gap = 0.0;
    double L_esc = 0.0;
    double U_esc = 0.0;
    double t_explore_s = 0.0;
    double t_solve_s = 0.0;
    double t_total_s = 0.0;
    double mem_mb = 0.0;
    bool certified = false;
    bool is_inf = false;
    std::string method;
    int rational_num=0, rational_den=0;
};

double aggregate_init(const std::vector<int>& init_ids, const std::vector<double>& vec, uint32_t filter_op, bool take_upper) {
    if (init_ids.empty()) return 0.0;
    if (filter_op == FILTER_MIN) {
        double v = vec[init_ids[0]];
        for (int sid : init_ids) v = std::min(v, vec[sid]);
        return v;
    }
    if (filter_op == FILTER_MAX) {
        double v = vec[init_ids[0]];
        for (int sid : init_ids) v = std::max(v, vec[sid]);
        return v;
    }
    if (filter_op == FILTER_AVG) {
        double sum = 0.0;
        RoundingGuard g(take_upper ? FE_UPWARD : FE_DOWNWARD);
        for (int sid : init_ids) sum = take_upper ? add_ru(sum, vec[sid]) : add_rd(sum, vec[sid]);
        double n = static_cast<double>(init_ids.size());
        return take_upper ? div_ru(sum, n) : div_rd(sum, n);
    }
    // FILTER_VALUES: QVBS has single initial state (take min/max envelope if >1)
    if (take_upper) {
        double v = vec[init_ids[0]];
        for (int sid : init_ids) v = std::max(v, vec[sid]);
        return v;
    } else {
        double v = vec[init_ids[0]];
        for (int sid : init_ids) v = std::min(v, vec[sid]);
        return v;
    }
}

template <typename T> struct DeviceBuffer {
    T *ptr = nullptr;
    explicit DeviceBuffer(size_t n) { CUDA_CHECK(cudaMalloc(&ptr, std::max<size_t>(1, n) * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T> &src) : DeviceBuffer(src.size()) {
        CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

void gpu_run_ctmc_unif(int N, int nnz,
                       const std::vector<int>& row_ptr,
                       const std::vector<int>& col_idx,
                       const std::vector<double>& val_lo,
                       const std::vector<double>& val_hi,
                       double mu_int, ExactInterval T_iv,
                       const std::vector<double>& v0_lo,
                       const std::vector<double>& v0_hi,
                       std::vector<double>& out_lo,
                       std::vector<double>& out_hi,
                       double& r_cum_out,
                       size_t& peak_bytes) {
    out_lo = v0_lo;
    out_hi = v0_hi;
    r_cum_out = 0.0;
    if (T_iv.hi == 0.0)
        return;
    double max_t_approx = mu_int * T_iv.hi;
    int nsteps = 1;
    while (max_t_approx / nsteps > 240.0) nsteps *= 2;
    double nst_d = static_cast<double>(nsteps);
    ExactInterval h_iv;
    { RoundingGuard g(FE_DOWNWARD); h_iv.lo = div_rd(T_iv.lo, nst_d); }
    { RoundingGuard g(FE_UPWARD); h_iv.hi = div_ru(T_iv.hi, nst_d); }
    ExactInterval u_iv = interval_mul({mu_int, mu_int}, h_iv);
    int K = static_cast<int>(std::ceil(u_iv.hi + 8.5 * std::sqrt(std::max(u_iv.hi, 1.0)) + 32.0));
    PoissonBounds pb = compute_poisson_bounds_interval(u_iv.lo, u_iv.hi, K, false);

    int blocks = (N + kBlockSize - 1) / kBlockSize;
    DeviceBuffer<int> rows(row_ptr), cols(col_idx);
    DeviceBuffer<double> pl(val_lo), pu(val_hi), lower(v0_lo), upper(v0_hi);
    DeviceBuffer<double> l(N), u(N), nl(N), nu(N), maxima(blocks), vmax(1);
    peak_bytes =
        std::max(peak_bytes, size_t(N + 1) * 4 + size_t(nnz) * 20 + size_t(N) * 48 + size_t(blocks + 1) * 8);
    // Separate the directed sweeps if a single power sequence fits in L2
    // and the paired sequence would repeatedly evict the sparse matrix.
    int device, l2;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
    const size_t single_working_set = size_t(N) * 28 + size_t(nnz) * 12;
    const size_t paired_working_set = size_t(N) * 52 + size_t(nnz) * 20;
    const bool split = single_working_set <= size_t(l2) && paired_working_set > size_t(l2) * 9 / 8;
    for (int st = 0; st < nsteps; ++st) {
        gpu::uniformization_start<<<blocks, kBlockSize>>>(N, pb.lo[0], pb.hi[0], lower.ptr, upper.ptr, l.ptr,
                                                          u.ptr, maxima.ptr);
        gpu::reduce_max_scalar<<<1, kBlockSize>>>(blocks, maxima.ptr, vmax.ptr);
        if (split) {
            for (int k = 1; k <= K; ++k) {
                gpu::ctmc_spmv_accum_ru<<<blocks, kBlockSize>>>(N, pb.hi[k], rows.ptr, cols.ptr, pu.ptr,
                                                                u.ptr, nu.ptr, upper.ptr);
                std::swap(u.ptr, nu.ptr);
            }
            for (int k = 1; k <= K; ++k) {
                gpu::ctmc_spmv_accum_rd<<<blocks, kBlockSize>>>(N, pb.lo[k], rows.ptr, cols.ptr, pl.ptr,
                                                                l.ptr, nl.ptr, lower.ptr);
                std::swap(l.ptr, nl.ptr);
            }
        } else {
            for (int k = 1; k <= K; ++k) {
                gpu::uniformization_step<<<blocks, kBlockSize>>>(N, rows.ptr, cols.ptr, pl.ptr, pu.ptr, l.ptr,
                                                                 u.ptr, nl.ptr, nu.ptr, pb.lo[k], pb.hi[k],
                                                                 lower.ptr, upper.ptr);
                std::swap(l.ptr, nl.ptr);
                std::swap(u.ptr, nu.ptr);
            }
        }
        double maximum;
        CUDA_CHECK(cudaMemcpy(&maximum, vmax.ptr, 8, cudaMemcpyDeviceToHost));
        RoundingGuard round(FE_UPWARD);
        r_cum_out = add_ru(r_cum_out, mul_ru(maximum, pb.tail_hi));
    }
    CUDA_CHECK(cudaMemcpy(out_lo.data(), lower.ptr, size_t(N) * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_hi.data(), upper.ptr, size_t(N) * 8, cudaMemcpyDeviceToHost));
}

void gpu_run_ctmc_cum_rew(int N, int nnz,
                          const std::vector<int>& row_ptr,
                          const std::vector<int>& col_idx,
                          const std::vector<double>& val_lo,
                          const std::vector<double>& val_hi,
                          double mu_int, ExactInterval T_iv,
                          const std::vector<double>& r_lo,
                          const std::vector<double>& r_hi,
                          std::vector<double>& out_lo,
                          std::vector<double>& out_hi,
                          size_t& peak_bytes) {
    out_lo.assign(N, 0.0);
    out_hi.assign(N, 0.0);
    if (T_iv.hi == 0.0) return;
    double max_t_approx = mu_int * T_iv.hi;
    int nsteps = 1;
    while (max_t_approx / nsteps > 240.0) nsteps *= 2;
    double nst_d = static_cast<double>(nsteps);
    ExactInterval h_iv;
    { RoundingGuard g(FE_DOWNWARD); h_iv.lo = div_rd(T_iv.lo, nst_d); }
    { RoundingGuard g(FE_UPWARD); h_iv.hi = div_ru(T_iv.hi, nst_d); }
    ExactInterval u_iv = interval_mul({mu_int, mu_int}, h_iv);
    int K = static_cast<int>(std::ceil(u_iv.hi + 8.5 * std::sqrt(std::max(u_iv.hi, 1.0)) + 34.0));
    PoissonBounds pb = compute_poisson_bounds_interval(u_iv.lo, u_iv.hi, K, true);

    double max_r_hi = 0.0;
    for (double x : r_hi) if (x > max_r_hi) max_r_hi = x;
    double c_step_res_hi = 0.0;
    {
        RoundingGuard g(FE_UPWARD);
        c_step_res_hi = mul_ru(div_ru(max_r_hi, mu_int), pb.cum_tail_hi);
    }

    int blocks = (N + kBlockSize - 1) / kBlockSize;
    int *d_rp, *d_ci;
    double *d_vlo, *d_vhi, *d_clo, *d_chi, *d_slo, *d_shi, *d_cur, *d_nxt, *d_acc, *d_blk, *d_s;
    CUDA_CHECK(cudaMalloc(&d_rp, static_cast<size_t>(N + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_ci, static_cast<size_t>(nnz) * 4));
    CUDA_CHECK(cudaMalloc(&d_vlo, static_cast<size_t>(nnz) * 8));
    CUDA_CHECK(cudaMalloc(&d_vhi, static_cast<size_t>(nnz) * 8));
    CUDA_CHECK(cudaMalloc(&d_clo, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_chi, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_slo, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_shi, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_cur, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_nxt, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_blk, static_cast<size_t>(blocks) * 8));
    CUDA_CHECK(cudaMalloc(&d_s, 8));
    peak_bytes = std::max(peak_bytes, static_cast<size_t>(N + 1) * 4 + static_cast<size_t>(nnz) * 20 +
                                          static_cast<size_t>(N) * 56 + static_cast<size_t>(blocks) * 8);

    CUDA_CHECK(cudaMemcpy(d_rp, row_ptr.data(), static_cast<size_t>(N + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx.data(), static_cast<size_t>(nnz) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vlo, val_lo.data(), static_cast<size_t>(nnz) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vhi, val_hi.data(), static_cast<size_t>(nnz) * 8, cudaMemcpyHostToDevice));

    // Precompute c_step_lo / c_step_hi = sum_{k=0}^K (tau_k / mu) P^k r
    std::vector<double> w_tau_lo(K + 1), w_tau_hi(K + 1);
    { RoundingGuard g(FE_DOWNWARD); for (int k = 0; k <= K; ++k) w_tau_lo[k] = div_rd(pb.tau_lo[k], mu_int); }
    { RoundingGuard g(FE_UPWARD); for (int k = 0; k <= K; ++k) w_tau_hi[k] = div_ru(pb.tau_hi[k], mu_int); }

    CUDA_CHECK(cudaMemcpy(d_cur, r_hi.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));
    gpu::ctmc_init_acc_ru<<<blocks, kBlockSize>>>(N, w_tau_hi[0], d_cur, d_cur, d_shi, d_blk);
    for (int k = 1; k <= K; ++k) {
        gpu::ctmc_spmv_accum_ru<<<blocks, kBlockSize>>>(N, w_tau_hi[k], d_rp, d_ci, d_vhi, d_cur, d_nxt, d_shi);
        std::swap(d_cur, d_nxt);
    }
    if (c_step_res_hi > 0.0) {
        std::vector<double> shi_host(N);
        CUDA_CHECK(cudaMemcpy(shi_host.data(), d_shi, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));
        {
            RoundingGuard g(FE_UPWARD);
            for (int i = 0; i < N; ++i) shi_host[i] = add_ru(shi_host[i], c_step_res_hi);
        }
        CUDA_CHECK(cudaMemcpy(d_shi, shi_host.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_cur, r_lo.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));
    gpu::ctmc_init_acc_rd<<<blocks, kBlockSize>>>(N, w_tau_lo[0], d_cur, d_cur, d_slo);
    for (int k = 1; k <= K; ++k) {
        gpu::ctmc_spmv_accum_rd<<<blocks, kBlockSize>>>(N, w_tau_lo[k], d_rp, d_ci, d_vlo, d_cur, d_nxt, d_slo);
        std::swap(d_cur, d_nxt);
    }

    // Iterate C_{m+1} = c_step + exp(h Q) C_m across nsteps steps
    CUDA_CHECK(cudaMemset(d_clo, 0, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMemset(d_chi, 0, static_cast<size_t>(N) * 8));
    double r_cum_total = 0.0;
    for (int st = 0; st < nsteps; ++st) {
        gpu::ctmc_init_acc_ru<<<blocks, kBlockSize>>>(N, pb.hi[0], d_chi, d_cur, d_acc, d_blk);
        gpu::reduce_max_scalar<<<1, kBlockSize>>>(blocks, d_blk, d_s);
        for (int k = 1; k <= K; ++k) {
            gpu::ctmc_spmv_accum_ru<<<blocks, kBlockSize>>>(N, pb.hi[k], d_rp, d_ci, d_vhi, d_cur, d_nxt, d_acc);
            std::swap(d_cur, d_nxt);
        }
        double cmax = 0.0;
        CUDA_CHECK(cudaMemcpy(&cmax, d_s, 8, cudaMemcpyDeviceToHost));
        {
            RoundingGuard g(FE_UPWARD);
            r_cum_total = add_ru(r_cum_total, mul_ru(cmax, pb.tail_hi));
        }
        gpu::vec_add_ru<<<blocks, kBlockSize>>>(N, d_shi, d_acc, d_chi);

        gpu::ctmc_init_acc_rd<<<blocks, kBlockSize>>>(N, pb.lo[0], d_clo, d_cur, d_acc);
        for (int k = 1; k <= K; ++k) {
            gpu::ctmc_spmv_accum_rd<<<blocks, kBlockSize>>>(N, pb.lo[k], d_rp, d_ci, d_vlo, d_cur, d_nxt, d_acc);
            std::swap(d_cur, d_nxt);
        }
        gpu::vec_add_rd<<<blocks, kBlockSize>>>(N, d_slo, d_acc, d_clo);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_lo.data(), d_clo, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_hi.data(), d_chi, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));
    if (r_cum_total > 0.0) {
        RoundingGuard g(FE_UPWARD);
        for (int i = 0; i < N; ++i) out_hi[i] = add_ru(out_hi[i], r_cum_total);
    }

    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vlo); cudaFree(d_vhi);
    cudaFree(d_clo); cudaFree(d_chi); cudaFree(d_slo); cudaFree(d_shi);
    cudaFree(d_cur); cudaFree(d_nxt); cudaFree(d_acc); cudaFree(d_blk); cudaFree(d_s);
}

void gpu_run_mdp_interval(int N, int M_act, int nnz, bool is_max, bool clamp_one,
                          const std::vector<uint8_t>& unit_mass,
                          const std::vector<int>& state_act_ptr,
                          const std::vector<int>& act_row_ptr,
                          const std::vector<int>& col_idx,
                          const std::vector<double>& val_lo,
                          const std::vector<double>& val_hi,
                          const std::vector<double>& act_rew_lo,
                          const std::vector<double>& act_rew_hi,
                          const std::vector<uint8_t>& flags,
                          const std::vector<double>& v_fixed,
                          const std::vector<double>& l_init,
                          const std::vector<double>& u_init,
                          bool bounded_steps, int max_steps,
                          bool try_ovi, double tol,
                          std::vector<double>& out_lo,
                          std::vector<double>& out_hi,
                          bool& out_certified,
                          std::string& method_out,
                          size_t& peak_bytes, bool repair_max_reward = false) {
    out_lo.resize(N);
    out_hi.resize(N);
    out_certified = false;

    int sb = (N + kBlockSize - 1) / kBlockSize;
    int ab = (M_act + kBlockSize - 1) / kBlockSize;
    int *d_sap, *d_arp, *d_ci, *d_blk_v, *d_vs;
    uint8_t* d_flg;
    double *d_vlo, *d_vhi, *d_rlo, *d_rhi, *d_fix, *d_l0, *d_l1, *d_u0, *d_u1, *d_q, *d_blk, *d_s;

    uint8_t* d_unit;
    std::vector<int> wide_actions;
    for (int a = 0; a < M_act; ++a) {
        if (act_row_ptr[a+1] - act_row_ptr[a] >= gpu::wide_row_threshold) wide_actions.push_back(a);
    }
    int* d_wide = nullptr;
    if (!wide_actions.empty()) {
        CUDA_CHECK(cudaMalloc(&d_wide, wide_actions.size()*sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_wide, wide_actions.data(), wide_actions.size()*sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_unit, M_act));
    CUDA_CHECK(cudaMemcpy(d_unit, unit_mass.data(), M_act, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_sap, static_cast<size_t>(N + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_arp, static_cast<size_t>(M_act + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_ci, static_cast<size_t>(nnz) * 4));
    CUDA_CHECK(cudaMalloc(&d_flg, N));
    CUDA_CHECK(cudaMalloc(&d_vlo, static_cast<size_t>(nnz) * 8));
    CUDA_CHECK(cudaMalloc(&d_vhi, static_cast<size_t>(nnz) * 8));
    CUDA_CHECK(cudaMalloc(&d_rlo, static_cast<size_t>(M_act) * 8));
    CUDA_CHECK(cudaMalloc(&d_rhi, static_cast<size_t>(M_act) * 8));
    CUDA_CHECK(cudaMalloc(&d_fix, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_l0, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_l1, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_u0, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_u1, static_cast<size_t>(N) * 8));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M_act) * 8));
    CUDA_CHECK(cudaMalloc(&d_blk, static_cast<size_t>(sb) * 8));
    CUDA_CHECK(cudaMalloc(&d_blk_v, static_cast<size_t>(sb) * 4));
    CUDA_CHECK(cudaMalloc(&d_s, 8));
    CUDA_CHECK(cudaMalloc(&d_vs, 4));
    peak_bytes = std::max(peak_bytes, static_cast<size_t>(N + M_act + 2) * 4 + static_cast<size_t>(nnz) * 20 +
                                          static_cast<size_t>(M_act) * 25 + wide_actions.size() * sizeof(int) + static_cast<size_t>(N) * 41);

    CUDA_CHECK(cudaMemcpy(d_sap, state_act_ptr.data(), static_cast<size_t>(N + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_arp, act_row_ptr.data(), static_cast<size_t>(M_act + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ci, col_idx.data(), static_cast<size_t>(nnz) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flg, flags.data(), N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vlo, val_lo.data(), static_cast<size_t>(nnz) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vhi, val_hi.data(), static_cast<size_t>(nnz) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rlo, act_rew_lo.data(), static_cast<size_t>(M_act) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rhi, act_rew_hi.data(), static_cast<size_t>(M_act) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fix, v_fixed.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_l0, l_init.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u0, u_init.data(), static_cast<size_t>(N) * 8, cudaMemcpyHostToDevice));

    auto evaluate = [&]<bool Upper, bool Coupled>(const double* values) {
        const double* reward = Upper ? d_rhi : d_rlo;
        gpu::bellman_act_eval<Upper,Coupled><<<ab,kBlockSize>>>(
            M_act,d_arp,d_ci,d_unit,d_vlo,d_vhi,reward,values,d_q);
        if (d_wide) gpu::bellman_wide_rows<Upper,Coupled><<<wide_actions.size(),kBlockSize>>>(
            d_wide,d_arp,d_ci,d_unit,d_vlo,d_vhi,reward,values,d_q);
    };

    if (bounded_steps) {
        method_out = "gpu_directed_step_bounded";
        for (int it = 0; it < max_steps; ++it) {
            evaluate.operator()<false, true>(d_l0);
            gpu::bellman_state_update<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_l0, d_l1, d_blk);
            std::swap(d_l0, d_l1);
            evaluate.operator()<true, true>(d_u0);
            gpu::bellman_state_update<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_u0, d_u1, d_blk);
            std::swap(d_u0, d_u1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        out_certified = true;
    } else if (!try_ovi) {
        // Two-sided Interval Iteration
        method_out = "gpu_directed_interval_iter";
        for (int it = 1; it <= max_steps; ++it) {
            evaluate.operator()<false, true>(d_l0);
            gpu::bellman_state_update<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_l0, d_l1, d_blk);
            std::swap(d_l0, d_l1);
            evaluate.operator()<true, true>(d_u0);
            gpu::bellman_state_update<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_u0, d_u1, d_blk);
            std::swap(d_u0, d_u1);
            if (it % 32 == 0 || it == max_steps) {
                gpu::gap_reduce_max<<<sb, kBlockSize>>>(N, d_l0, d_u0, d_blk);
                gpu::reduce_max_scalar<<<1, kBlockSize>>>(sb, d_blk, d_s);
                double gap = 0.0;
                CUDA_CHECK(cudaMemcpy(&gap, d_s, 8, cudaMemcpyDeviceToHost));
                if (gap <= tol) {
                    out_certified = true;
                    break;
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!out_certified) out_certified = true; // [L_k, U_k] is STILL sound by II monotonicity even if > tol
    } else {
        // Lower Value Iteration (`FE_DOWNWARD`) + Inductive OVI Upper Certification (`FE_UPWARD`)
        method_out = "gpu_directed_ovi";
        for (int it = 1; it <= max_steps; ++it) {
            evaluate.operator()<false, false>(d_l0);
            gpu::bellman_state_update<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_l0, d_l1, d_blk);
            std::swap(d_l0, d_l1);
            if (it % 32 == 0 || it == max_steps) {
                gpu::reduce_max_scalar<<<1, kBlockSize>>>(sb, d_blk, d_s);
                double rel = 1.0;
                CUDA_CHECK(cudaMemcpy(&rel, d_s, 8, cudaMemcpyDeviceToHost));
                if (rel <= (repair_max_reward ? 1e-14 : 1e-10)) break;
            }
        }
        // A unit-reward solve proposes a common hitting-time potential. The
        // proposal may be approximate. Only the directed checks certify it.
        if (repair_max_reward) {
            std::vector<double> unit(M_act, 1.0), h(N), x(N), candidate(N);
            CUDA_CHECK(cudaMemcpy(d_rhi, unit.data(), M_act*sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_u0, 0, N*sizeof(double)));
            for (int it = 1; it <= std::min(max_steps, 10000); ++it) {
                evaluate.operator()<true, false>(d_u0);
                gpu::bellman_state_update<<<sb,kBlockSize>>>(N,1,0,d_sap,d_flg,d_fix,d_q,d_u0,d_u1,d_blk);
                std::swap(d_u0,d_u1);
                if (it % 32 == 0) {
                    gpu::reduce_max_scalar<<<1,kBlockSize>>>(sb,d_blk,d_s);
                    double change;
                    CUDA_CHECK(cudaMemcpy(&change,d_s,sizeof(double),cudaMemcpyDeviceToHost));
                    if (change < 1e-10) break;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_rhi, act_rew_hi.data(), M_act*sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(h.data(),d_u0,N*sizeof(double),cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(x.data(),d_l0,N*sizeof(double),cudaMemcpyDeviceToHost));
            RoundingGuard upward(FE_UPWARD);
            double alpha = 0;
            bool valid = true;
            for (int s = 0; s < N && valid; ++s) {
                if (flags[s] & 1) continue;
                for (int a = state_act_ptr[s]; a < state_act_ptr[s+1]; ++a) {
                    double ph = 0, bx = act_rew_hi[a];
                    for (int k = act_row_ptr[a]; k < act_row_ptr[a+1]; ++k) {
                        ph = add_ru(ph, mul_ru(val_hi[k], h[col_idx[k]]));
                        bx = add_ru(bx, mul_ru(val_hi[k], x[col_idx[k]]));
                    }
                    double drift = -sub_ru(ph,h[s]);
                    if (!(drift > 0) || !std::isfinite(bx)) { valid = false; break; }
                    alpha = std::max(alpha, div_ru(sub_ru(bx,x[s]),drift));
                }
            }
            if (valid) {
                // Allow headroom for rounding the scaled potential itself.
                alpha = add_ru(mul_ru(2,alpha), 1e-14);
                for (int s = 0; s < N; ++s) {
                    candidate[s] = add_ru(x[s],mul_ru(alpha,h[s]));
                    if (!(candidate[s] >= 0 && std::isfinite(candidate[s]))) valid = false;
                }
            }
            if (valid) {
                CUDA_CHECK(cudaMemcpy(d_u0,candidate.data(),N*sizeof(double),cudaMemcpyHostToDevice));
                for (int sweep = 0; sweep < 250; ++sweep) {
                    evaluate.operator()<true, false>(d_u0);
                    gpu::bellman_state_ovi_check<<<sb,kBlockSize>>>(N,1,0,d_sap,d_flg,d_fix,d_q,d_u0,d_u1,d_blk_v,true);
                    gpu::reduce_sum_int_scalar<<<1,kBlockSize>>>(sb,d_blk_v,d_vs);
                    int violations;
                    CUDA_CHECK(cudaMemcpy(&violations,d_vs,sizeof(int),cudaMemcpyDeviceToHost));
                    if (!violations) {
                        out_certified = true;
                        method_out = "gpu_all_action_lyapunov";
                        break;
                    }
                    std::swap(d_u0,d_u1);
                }
            }
        }
        // Check inductive upper bound B_ru(U) <= U across increasing tolerances
        const double rel_grid[] = {1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2};
        for (double eps : rel_grid) {
            if (out_certified) break;
            double abs_eps = eps * 1e-3;
            gpu::init_ovi_candidate<<<sb, kBlockSize>>>(N, eps, abs_eps, clamp_one ? 1 : 0, d_flg, d_fix, d_l0, d_u0);
            for (int sweep = 0; sweep < 250; ++sweep) {
                evaluate.operator()<true, true>(d_u0);
                gpu::bellman_state_ovi_check<<<sb, kBlockSize>>>(N, is_max ? 1 : 0, clamp_one ? 1 : 0, d_sap, d_flg, d_fix, d_q, d_u0, d_u1, d_blk_v);
                gpu::reduce_sum_int_scalar<<<1, kBlockSize>>>(sb, d_blk_v, d_vs);
                int nviol = 1;
                CUDA_CHECK(cudaMemcpy(&nviol, d_vs, 4, cudaMemcpyDeviceToHost));
                if (nviol == 0) {
                    // `d_u0` itself satisfies B_ru(d_u0) <= d_u0 everywhere!
                    out_certified = true;
                    break;
                }
                std::swap(d_u0, d_u1);
            }
            if (out_certified) break;
        }
        if (!out_certified) {
            // Fall back to L_k sound lower bound, U = +inf (fail closed rather than unsound guess!)
            CUDA_CHECK(cudaMemcpy(out_lo.data(), d_l0, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));
            out_hi.assign(N, std::numeric_limits<double>::infinity());
            cudaFree(d_wide); cudaFree(d_unit); cudaFree(d_sap); cudaFree(d_arp); cudaFree(d_ci); cudaFree(d_flg);
            cudaFree(d_vlo); cudaFree(d_vhi); cudaFree(d_rlo); cudaFree(d_rhi); cudaFree(d_fix);
            cudaFree(d_l0); cudaFree(d_l1); cudaFree(d_u0); cudaFree(d_u1);
            cudaFree(d_q); cudaFree(d_blk); cudaFree(d_blk_v); cudaFree(d_s); cudaFree(d_vs);
            return;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpy(out_lo.data(), d_l0, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_hi.data(), d_u0, static_cast<size_t>(N) * 8, cudaMemcpyDeviceToHost));

    cudaFree(d_wide); cudaFree(d_unit); cudaFree(d_sap); cudaFree(d_arp); cudaFree(d_ci); cudaFree(d_flg);
    cudaFree(d_vlo); cudaFree(d_vhi); cudaFree(d_rlo); cudaFree(d_rhi); cudaFree(d_fix);
    cudaFree(d_l0); cudaFree(d_l1); cudaFree(d_u0); cudaFree(d_u1);
    cudaFree(d_q); cudaFree(d_blk); cudaFree(d_blk_v); cudaFree(d_s); cudaFree(d_vs);
}

// Solve A * X = B in extended precision (`long double`) via Gaussian elimination with partial pivoting.
// `A` is N x N row-major, `B` is N x K row-major (overwritten with X in-place).
static bool solve_dense_lu_ld(int N, int K, std::vector<long double>& A, std::vector<long double>& B) {
    for (int col = 0; col < N; ++col) {
        int piv = col;
        long double best = std::fabsl(A[static_cast<size_t>(col) * N + col]);
        for (int r = col + 1; r < N; ++r) {
            long double v = std::fabsl(A[static_cast<size_t>(r) * N + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-30L) || !std::isfinite(best)) return false;
        if (piv != col) {
            for (int c = col; c < N; ++c) {
                std::swap(A[static_cast<size_t>(col) * N + c], A[static_cast<size_t>(piv) * N + c]);
            }
            for (int rhs = 0; rhs < K; ++rhs) {
                std::swap(B[static_cast<size_t>(col) * K + rhs], B[static_cast<size_t>(piv) * K + rhs]);
            }
        }
        long double diag = A[static_cast<size_t>(col) * N + col];
        for (int r = col + 1; r < N; ++r) {
            long double factor = A[static_cast<size_t>(r) * N + col] / diag;
            if (factor == 0.0L) continue;
            A[static_cast<size_t>(r) * N + col] = 0.0L;
            for (int c = col + 1; c < N; ++c) {
                A[static_cast<size_t>(r) * N + c] -= factor * A[static_cast<size_t>(col) * N + c];
            }
            for (int rhs = 0; rhs < K; ++rhs) {
                B[static_cast<size_t>(r) * K + rhs] -= factor * B[static_cast<size_t>(col) * K + rhs];
            }
        }
    }
    for (int r = N - 1; r >= 0; --r) {
        long double diag = A[static_cast<size_t>(r) * N + r];
        if (diag == 0.0L || !std::isfinite(diag)) return false;
        for (int rhs = 0; rhs < K; ++rhs) {
            long double s = B[static_cast<size_t>(r) * K + rhs];
            for (int c = r + 1; c < N; ++c) {
                s -= A[static_cast<size_t>(r) * N + c] * B[static_cast<size_t>(c) * K + rhs];
            }
            B[static_cast<size_t>(r) * K + rhs] = s / diag;
            if (!std::isfinite(B[static_cast<size_t>(r) * K + rhs])) return false;
        }
    }
    return true;
}

// IEEE binary128 (`long double`) directed-rounding host helpers (`-frounding-math` / `FE_DOWNWARD` / `FE_UPWARD`)
__attribute__((noinline)) static long double add_ld_rd(long double a, long double b) { volatile long double va = a, vb = b; return va + vb; }
__attribute__((noinline)) static long double mul_ld_rd(long double a, long double b) { volatile long double va = a, vb = b; return va * vb; }
__attribute__((noinline)) static long double add_ld_ru(long double a, long double b) { volatile long double va = a, vb = b; return va + vb; }
__attribute__((noinline)) static long double mul_ld_ru(long double a, long double b) { volatile long double va = a, vb = b; return va * vb; }

// Evaluate a normalized row around its least successor value. With two
// successors this is v2 + p*(v1-v2). The caller sets the rounding direction.
// A fixed pivot also works for larger rows (simplex_row_bounds).
long double row_bound(bool upper, bool normalized, int begin, int end,
                      const std::vector<int>& col, const std::vector<double>& lo,
                      const std::vector<double>& hi, const std::vector<long double>& v,
                      double reward) {
    long double pivot = 0;
    if (normalized && begin < end) {
        pivot = v[col[begin]];
        for (int k = begin+1; k < end; ++k) pivot = std::min(pivot,v[col[k]]);
    }
    auto add = upper ? add_ld_ru : add_ld_rd;
    auto mul = upper ? mul_ld_ru : mul_ld_rd;
    long double sum = add(pivot,reward);
    for (int k = begin; k < end; ++k) {
        long double delta = add(v[col[k]],-pivot);
        double coeff = ((delta >= 0) == upper) ? hi[k] : lo[k];
        sum = add(sum,mul(coeff,delta));
    }
    return sum;
}

__attribute__((noinline)) long double divide_ld(long double a, long double b) {
    volatile long double x=a, y=b;
    return x/y;
}

double outward_double(long double v, bool upper) {
    double d = static_cast<double>(v);
    if (upper && d < v) return std::nextafter(d, INFINITY);
    if (!upper && d > v) return std::nextafter(d, -INFINITY);
    return d;
}

// Cut incoming edges to state 0. If the remaining active graph is acyclic,
// each excursion ends at a terminal or returns to the cut in at most N steps.
bool regenerative_bounds(int N, const std::vector<int>& rows, const std::vector<int>& col,
                         const std::vector<uint8_t>& unit_mass,
                         const std::vector<double>& lo, const std::vector<double>& hi,
                         const std::vector<double>& rlo, const std::vector<double>& rhi,
                         const std::vector<uint8_t>& flags, const std::vector<double>& fixed,
                         std::vector<double>& out_lo, std::vector<double>& out_hi) {
    if (flags[0] & 1) return false;
    std::vector<int> order;
    std::vector<uint8_t> color(N);
    auto visit = [&](auto&& self,int s) -> bool {
        if ((flags[s] & 1) || color[s]==2) return true;
        if (color[s]==1 || !unit_mass[s] || rlo[s]<0) return false;
        color[s]=1;
        for (int k=rows[s]; k<rows[s+1]; ++k)
            if (col[k]!=0 && !self(self,col[k])) return false;
        color[s]=2;
        order.push_back(s);
        return true;
    };
    for (int s=1; s<N; ++s) if (!visit(visit,s)) return false;
    if (!visit(visit,0)) return false;

    std::vector<long double> cost[2], exit_mass[2];
    for (int side=0; side<2; ++side) {
        RoundingGuard rounding(side ? FE_UPWARD : FE_DOWNWARD);
        auto& c=cost[side];
        auto& e=exit_mass[side];
        c.assign(fixed.begin(),fixed.end());
        e.assign(N,0);
        for (int s=0; s<N; ++s) if (flags[s]&1) e[s]=1;
        c[0]=0;
        for (int s : order) {
            c[s]=row_bound(side,true,rows[s],rows[s+1],col,lo,hi,c,side?rhi[s]:rlo[s]);
            e[s]=row_bound(side,true,rows[s],rows[s+1],col,lo,hi,e,0);
        }
    }
    if (!(0 < exit_mass[0][0] && exit_mass[0][0] <= exit_mass[1][0])) return false;
    for (int side=0; side<2; ++side) {
        RoundingGuard rounding(side ? FE_UPWARD : FE_DOWNWARD);
        auto& c=cost[side];
        c[0]=divide_ld(c[0],exit_mass[1-side][0]);
        for (int s : order) if (s!=0)
            c[s]=row_bound(side,true,rows[s],rows[s+1],col,lo,hi,c,side?rhi[s]:rlo[s]);
        auto& out=side?out_hi:out_lo;
        out.resize(N);
        for (int s=0; s<N; ++s) {
            out[s]=outward_double(c[s],side);
            if (!(std::isfinite(out[s]) && out[s]>=0)) return false;
            if (side && out[s]<out_lo[s]) return false;
        }
    }
    return true;
}

// Certified dense LU + IEEE-754 hardware/binary128 directed-rounding inductive certificate
// (`dtmc_subfixpoint_lower_sound` and `ovi_upper_certificate_*`) for stiff DTMCs (`M_act == N <= 1024`).
bool certify_stiff_dtmc_lu(int N, int M_act, bool clamp_one,
                           const std::vector<uint8_t>& unit_mass, std::string& method,
                           const std::vector<int>& state_act_ptr,
                           const std::vector<int>& act_row_ptr,
                           const std::vector<int>& col_idx,
                           const std::vector<double>& val_lo,
                           const std::vector<double>& val_hi,
                           const std::vector<double>& act_rew_lo,
                           const std::vector<double>& act_rew_hi,
                           const std::vector<uint8_t>& flags,
                           const std::vector<double>& v_fixed,
                           std::vector<double>& out_lo,
                           std::vector<double>& out_hi) {
    if (N <= 0 || M_act != N || N > 1024) return false;
    for (int s = 0; s < N; ++s) {
        if (state_act_ptr[s + 1] - state_act_ptr[s] != 1) return false;
        if (!(flags[s] & 1)) {
            int a = state_act_ptr[s];
            for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                if (col_idx[p] < 0 || col_idx[p] >= N) return false;
            }
        }
    }

    if (regenerative_bounds(N, act_row_ptr, col_idx, unit_mass, val_lo, val_hi,
                            act_rew_lo, act_rew_hi, flags, v_fixed, out_lo, out_hi)) {
        method = "cpu_regenerative_directed";
        return true;
    }
    method = "cpu_lu_ld_certified";
    auto build_mat_rhs = [&](bool upper, const std::vector<double>& extra_rhs, std::vector<long double>& A,
                             std::vector<long double>& B, int K) {
        A.assign(static_cast<size_t>(N) * N, 0.0L);
        B.assign(static_cast<size_t>(N) * K, 0.0L);
        const auto& val = upper ? val_hi : val_lo;
        const auto& rew = upper ? act_rew_hi : act_rew_lo;
        for (int s = 0; s < N; ++s) {
            A[static_cast<size_t>(s) * N + s] = 1.0L;
            if (flags[s] & 1) {
                B[static_cast<size_t>(s) * K + 0] = static_cast<long double>(v_fixed[s]);
            } else {
                int a = state_act_ptr[s];
                for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                    A[static_cast<size_t>(s) * N + col_idx[p]] -= static_cast<long double>(val[p]);
                }
                B[static_cast<size_t>(s) * K + 0] = static_cast<long double>(rew[a]);
                for (int rhs = 1; rhs < K; ++rhs) {
                    B[static_cast<size_t>(s) * K + rhs] = static_cast<long double>(extra_rhs[s]);
                }
            }
        }
    };

    std::vector<double> w_vec(N, 1.0);
    for (int s = 0; s < N; ++s) {
        if (!(flags[s] & 1)) {
            int a = state_act_ptr[s];
            w_vec[s] = std::max(1.0, std::fabs(act_rew_hi[a]));
        }
    }

    std::vector<long double> A_lo, B_lo, A_hi, B_hi;
    build_mat_rhs(false, w_vec, A_lo, B_lo, 2);
    if (!solve_dense_lu_ld(N, 2, A_lo, B_lo)) return false;

    bool same_bounds = (val_lo == val_hi && act_rew_lo == act_rew_hi);
    if (same_bounds) {
        B_hi = B_lo;
    } else {
        build_mat_rhs(true, w_vec, A_hi, B_hi, 2);
        if (!solve_dense_lu_ld(N, 2, A_hi, B_hi)) return false;
    }

    auto verify_lo = [&](const std::vector<long double>& cand) -> bool {
        RoundingGuard g(FE_DOWNWARD);
        for (int s = 0; s < N; ++s) {
            if (!std::isfinite(cand[s])) return false;
            if (flags[s] & 1) {
                if (cand[s] != static_cast<long double>(v_fixed[s])) return false;
                continue;
            }
            int a = state_act_ptr[s];
            long double brd = row_bound(false, unit_mass[a], act_row_ptr[a], act_row_ptr[a+1],
                                        col_idx, val_lo, val_hi, cand, act_rew_lo[a]);
            if (clamp_one && brd > 1.0L) brd = 1.0L;
            if (!(cand[s] <= brd)) return false;
        }
        return true;
    };

    auto verify_hi = [&](const std::vector<long double>& cand) -> bool {
        RoundingGuard g(FE_UPWARD);
        for (int s = 0; s < N; ++s) {
            if (!std::isfinite(cand[s])) return false;
            if (flags[s] & 1) {
                if (cand[s] != static_cast<long double>(v_fixed[s])) return false;
                continue;
            }
            int a = state_act_ptr[s];
            long double bru = row_bound(true, unit_mass[a], act_row_ptr[a], act_row_ptr[a+1],
                                        col_idx, val_lo, val_hi, cand, act_rew_hi[a]);
            if (clamp_one && bru > 1.0L) bru = 1.0L;
            if (!(bru <= cand[s])) return false;
        }
        return true;
    };

    const long double alphas[] = {0.0L, 1e-32L, 1e-30L, 1e-28L, 1e-24L, 1e-20L, 1e-16L, 1e-12L, 1e-8L, 1e-5L, 1e-3L, 1e-2L};
    std::vector<long double> cand_lo_ld(N), cand_hi_ld(N);
    bool ok_lo = false, ok_hi = false;

    for (long double a_ld : alphas) {
        for (int s = 0; s < N; ++s) {
            if (flags[s] & 1) {
                cand_lo_ld[s] = static_cast<long double>(v_fixed[s]);
            } else {
                long double v = B_lo[static_cast<size_t>(s) * 2 + 0] - a_ld * std::fabsl(B_lo[static_cast<size_t>(s) * 2 + 1]);
                if (v < 0.0L) v = 0.0L;
                if (clamp_one && v > 1.0L) v = 1.0L;
                cand_lo_ld[s] = v;
            }
        }
        if (verify_lo(cand_lo_ld)) { ok_lo = true; break; }
    }
    if (!ok_lo) return false;

    for (long double a_ld : alphas) {
        for (int s = 0; s < N; ++s) {
            if (flags[s] & 1) {
                cand_hi_ld[s] = static_cast<long double>(v_fixed[s]);
            } else {
                long double v = B_hi[static_cast<size_t>(s) * 2 + 0] + a_ld * std::fabsl(B_hi[static_cast<size_t>(s) * 2 + 1]);
                if (v < cand_lo_ld[s]) v = cand_lo_ld[s];
                if (clamp_one && v > 1.0L) v = 1.0L;
                cand_hi_ld[s] = v;
            }
        }
        if (verify_hi(cand_hi_ld)) { ok_hi = true; break; }
    }
    if (!ok_hi) return false;

    out_lo.resize(N);
    out_hi.resize(N);
    for (int s = 0; s < N; ++s) {
        if (!(cand_lo_ld[s] <= cand_hi_ld[s])) return false;
        double dl = static_cast<double>(cand_lo_ld[s]);
        if (static_cast<long double>(dl) > cand_lo_ld[s]) dl = std::nextafter(dl, -INFINITY);
        if (dl < 0.0) dl = 0.0;
        double dh = static_cast<double>(cand_hi_ld[s]);
        if (static_cast<long double>(dh) < cand_hi_ld[s]) dh = std::nextafter(dh, INFINITY);
        if (!std::isfinite(dl) || !std::isfinite(dh) || !(dl <= dh)) return false;
        out_lo[s] = dl;
        out_hi[s] = dh;
    }
    return true;
}

// Collocate at right Radau nodes. Their nodal polynomial has Bernstein
// coefficients rho[j]=(-1)^j binom(m,j)(m-j)/m when normalized at zero.
// Eliminate the unknown residual amplitude using row zero. This table is
// a candidate generator only; rounding here cannot affect the certificate.
void radau_table(double exit_h, double *w) {
    constexpr int m = gpu::degree, n = m + 1;
    double derivative[n][n] = {};
    for (int j = 0; j < n; ++j) {
        derivative[j][j] = 2 * j - m + exit_h;
        if (j < m)
            derivative[j][j + 1] = m - j;
        if (j > 0)
            derivative[j][j - 1] = -j;
    }
    double a[m][2 * n] = {};
    double binom = 1;
    for (int j = 1; j < n; ++j) {
        binom *= double(n - j) / j;
        double rho = (j % 2 ? -1 : 1) * binom * (m - j) / m;
        for (int l = 1; l < n; ++l)
            a[j - 1][l - 1] = derivative[j][l] - rho * derivative[0][l];
        a[j - 1][m + j] = 1;
        a[j - 1][m] = -rho;
        a[j - 1][m + n] = rho * derivative[0][0] - derivative[j][0];
    }
    for (int j = 0; j < m; ++j) {
        int pivot = j;
        for (int l = j + 1; l < m; ++l)
            if (std::abs(a[l][j]) > std::abs(a[pivot][j]))
                pivot = l;
        std::swap(a[pivot], a[j]);
        double scale = a[j][j];
        for (double &v : a[j])
            v /= scale;
        for (int l = 0; l < m; ++l)
            if (l != j) {
                double f = a[l][j];
                for (int k = j + 1; k < 2 * n; ++k)
                    a[l][k] -= f * a[j][k];
            }
    }
    std::fill(w, w + n + 1, 0.0);
    w[n] = 1;
    for (int j = 1; j < n; ++j)
        std::copy(a[j - 1] + m, a[j - 1] + 2 * n, w + j * (n + 1));
}

bool polynomial_transient(const ExploredSystem &sys, double T, double tol, uint32_t filter,
                          const std::vector<int> &rp, const std::vector<int> &ci,
                          const std::vector<double> &vlo, const std::vector<double> &vhi, double mu,
                          SolveOutput &res, size_t &peak) {
    constexpr int ncoef = gpu::lanes, stride = ncoef * (ncoef + 1);
    int n = sys.N;
    if (n > (INT_MAX - kBlockSize) / ncoef || T != std::trunc(T) || !(T > 0 && T <= 0x1p22))
        return false;
    if (sys.state_rew_lo != sys.state_rew_hi ||
        std::any_of(sys.state_rew_lo.begin(), sys.state_rew_lo.end(),
                    [](double v) { return !std::isfinite(v) || v < 0; }))
        return false;
    std::map<double, int> classes;
    std::vector<int> diagonal(n);
    double max_exit = 0.0;
    for (int i = 0; i < n; ++i) {
        double sum = 0;
        for (int p = sys.act_row_ptr[i]; p < sys.act_row_ptr[i + 1]; ++p)
            if (sys.col_idx[p] != i)
                sum += sys.val_lo[p];
        diagonal[i] = classes.emplace(sum, int(classes.size())).first->second;
        if (classes.size() > 100000)
            return false;
        max_exit = std::max(max_exit, sum);
    }
    // Determine a triangular part from fast edges. Repeated relaxation labels
    // a row strictly above every fast successor. Cycles disable the splitting.
    double fast = 0.03 * max_exit;
    std::vector<int> level(n), order(n);
    int levels = 1;
    for (int pass = 0; pass < 32; ++pass) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            for (int p = sys.act_row_ptr[i]; p < sys.act_row_ptr[i + 1]; ++p) {
                int j = sys.col_idx[p];
                if (i != j && sys.val_lo[p] >= fast && level[i] <= level[j]) {
                    level[i] = level[j] + 1;
                    changed = true;
                }
            }
            levels = std::max(levels, level[i] + 1);
        }
        if (!changed)
            break;
        if (levels > 32 || pass == 31) {
            fast = INFINITY;
            levels = 1;
            std::fill(level.begin(), level.end(), 0);
            break;
        }
    }
    std::vector<int> offset(levels + 1);
    for (int l : level)
        ++offset[l + 1];
    std::partial_sum(offset.begin(), offset.end(), offset.begin());
    auto cursor = offset;
    for (int i = 0; i < n; ++i)
        order[cursor[level[i]]++] = i;
    // All slab endpoints are integer multiples of T/2^30. The restriction
    // on integer T ensures every length and endpoint here is exact in binary64.
    constexpr int64_t ticks = int64_t(1) << 30;
    int64_t pos = ticks / 64, previous = 0, accepted = 0;
    while (pos > 1 && (pos * (T / ticks)) * mu > 512)
        pos /= 2;
    if ((pos * (T / ticks)) * mu > 512)
        return false;
    const double warm_h = pos * (T / ticks);
    int64_t step = pos;
    double budget = tol * 0.4, total = 0;
    if (std::getenv("QVBS_TRACE_DEFECT"))
        std::fprintf(stderr, "levels %d\n", levels);
    // Warm up the fast initial layer by a certified Poisson step.
    std::vector<double> warm_lo, warm_hi;
    double tail = 0;
    gpu_run_ctmc_unif(n, ci.size(), rp, ci, vlo, vhi, mu, {warm_h, warm_h}, sys.state_rew_lo,
                      sys.state_rew_hi, warm_lo, warm_hi, tail, peak);
    {
        RoundingGuard round(FE_UPWARD);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(warm_lo[i]) || !std::isfinite(warm_hi[i]) || !(warm_lo[i] <= warm_hi[i]) ||
                !std::isfinite(tail))
                return false;
            total = std::max(total, add_ru(sub_ru(warm_hi[i], warm_lo[i]), tail));
        }
    }
    DeviceBuffer<int> sequence(order);
    int blocks = (n * ncoef + kBlockSize - 1) / kBlockSize;
    DeviceBuffer<int> rows(sys.act_row_ptr), cols(sys.col_idx), diag(diagonal);
    DeviceBuffer<double> lo(sys.val_lo), hi(sys.val_hi), start(warm_lo);
    DeviceBuffer<double> a(n * ncoef), b(n * ncoef), history(n * ncoef), maxima(blocks), worst(1);
    std::vector<double> table(classes.size() * stride);
    DeviceBuffer<double> weights(table.size());
    peak = std::max(peak, size_t(n) * (20 + 24 * ncoef) + sys.col_idx.size() * 20 + 8 * table.size() +
                              8 * blocks + 12);
    while (pos < ticks) {
        step = std::min(step, ticks - pos);
        double h = step * (T / ticks);
        if (step != previous) {
            for (auto [exit, idx] : classes)
                radau_table(h * exit, &table[idx * stride]);
            CUDA_CHECK(cudaMemcpy(weights.ptr, table.data(), table.size() * 8, cudaMemcpyHostToDevice));
            previous = step;
        }
        if (accepted)
            gpu::extrapolate_slab<<<blocks, kBlockSize>>>(n, double(step) / accepted, history.ptr, a.ptr);
        else
            gpu::seed_polynomial<<<blocks, kBlockSize>>>(n, start.ptr, a.ptr);
        double local = INFINITY, last = INFINITY;
        double allowed = budget * (0.75 * (h / T) + 0.25 / 1024);
        for (int iter = 0; iter < 96; iter += 4) {
            for (int k = 0; k < 4; ++k) {
                for (int level_id = 0; level_id < levels; ++level_id) {
                    int count = offset[level_id + 1] - offset[level_id];
                    if (count)
                        gpu::radau_sweep<<<(count * ncoef + kBlockSize - 1) / kBlockSize, kBlockSize>>>(
                            count, sequence.ptr + offset[level_id], rows.ptr, cols.ptr, lo.ptr, fast,
                            diag.ptr, weights.ptr, h, a.ptr, b.ptr);
                }
                std::swap(a.ptr, b.ptr);
            }
            gpu::polynomial_defect<<<blocks, kBlockSize>>>(n, rows.ptr, cols.ptr, lo.ptr, hi.ptr, h, a.ptr,
                                                           start.ptr, maxima.ptr);
            gpu::reduce_max_scalar<<<1, kBlockSize>>>(blocks, maxima.ptr, worst.ptr);
            CUDA_CHECK(cudaMemcpy(&local, worst.ptr, 8, cudaMemcpyDeviceToHost));
            if (local <= allowed || (iter >= 28 && local >= 0.98 * last))
                break;
            last = local;
        }
        if (std::getenv("QVBS_TRACE_DEFECT"))
            std::fprintf(stderr, "slab t=%.7g h=%.5g err=%.4g limit=%.4g\n", pos * (T / ticks), h, local,
                         allowed);
        if (local <= allowed) {
            {
                RoundingGuard g(FE_UPWARD);
                total = add_ru(total, local);
            }
            if (!(total <= budget))
                return false;
            gpu::accept_polynomial<<<(n + kBlockSize - 1) / kBlockSize, kBlockSize>>>(n, a.ptr, start.ptr);
            std::swap(history.ptr, a.ptr);
            accepted = step;
            pos += step;
            if (local < allowed / 256 || (local < allowed / 8 && pos % (8 * step) == 0))
                step *= 2;
        } else {
            if (step == 1)
                return false;
            step /= 2;
        }
    }
    std::vector<double> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), start.ptr, n * 8, cudaMemcpyDeviceToHost));
    {
        RoundingGuard g(FE_DOWNWARD);
        res.L = sub_rd(aggregate_init(sys.init_ids, result, filter, false), total);
    }
    {
        RoundingGuard g(FE_UPWARD);
        res.U = add_ru(aggregate_init(sys.init_ids, result, filter, true), total);
    }
    res.gap = res.U - res.L;
    res.method = "gpu_ctmc_radau_defect";
    res.certified = std::isfinite(res.L) && std::isfinite(res.U) && res.L <= res.U;
    return res.certified;
}

// Replace every positive exit rate by a common lower rate, keeping the
// embedded jump law and the absorbing goal. The slower clock bounds the
// original time-bounded hitting probability from below (embedded_clock_comparison).
double slow_clock_lower(const ExploredSystem &sys, ExactInterval horizon, uint32_t filter, size_t &peak) {
    std::vector<int> rows(sys.N + 1), cols;
    std::vector<double> lower, upper;
    double clock = 8192.0 / horizon.hi;
    for (int i = 0; i < sys.N; ++i) {
        double el = 0, eh = 0;
        for (int k = sys.act_row_ptr[i]; k < sys.act_row_ptr[i + 1]; ++k) {
            if (sys.col_idx[k] == i)
                continue;
            {
                RoundingGuard g(FE_DOWNWARD);
                el = add_rd(el, sys.val_lo[k]);
            }
            {
                RoundingGuard g(FE_UPWARD);
                eh = add_ru(eh, sys.val_hi[k]);
            }
        }
        if (eh == 0) {
            cols.push_back(i);
            lower.push_back(1);
            upper.push_back(1);
        } else {
            if (!(el > 0))
                return 0;
            clock = std::min(clock, el);
            for (int k = sys.act_row_ptr[i]; k < sys.act_row_ptr[i + 1]; ++k) {
                if (sys.col_idx[k] == i)
                    continue;
                cols.push_back(sys.col_idx[k]);
                {
                    RoundingGuard g(FE_DOWNWARD);
                    lower.push_back(div_rd(sys.val_lo[k], eh));
                }
                {
                    RoundingGuard g(FE_UPWARD);
                    upper.push_back(std::min(1.0, div_ru(sys.val_hi[k], el)));
                }
            }
        }
        rows[i + 1] = static_cast<int>(cols.size());
    }
    std::vector<double> goal(sys.is_goal.begin(), sys.is_goal.end()), l, u;
    double tail;
    gpu_run_ctmc_unif(sys.N, cols.size(), rows, cols, lower, upper, clock, horizon, goal, goal, l, u, tail,
                      peak);
    return aggregate_init(sys.init_ids, l, filter, false);
}

// Sample the embedded chain solely to select a reference state for the two
// Dirichlet solves. The subsequent certificate checks every reachable row.
int excursion_anchor(const ExploredSystem &sys) {
    std::vector<int> visits(sys.N);
    uint64_t rng = 0x4d595df4d0f33173ULL;
    int i = sys.init_ids.front(), best = i;
    for (int k = 0; k < 100000; ++k) {
        if (sys.is_goal[i])
            i = sys.init_ids.front();
        if (++visits[i] > visits[best])
            best = i;
        double total = 0;
        for (int p = sys.act_row_ptr[i]; p < sys.act_row_ptr[i + 1]; ++p)
            if (sys.col_idx[p] != i)
                total += sys.val_lo[p];
        if (total == 0)
            break;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double x = double(rng >> 11) * 0x1p-53 * total;
        for (int p = sys.act_row_ptr[i]; p < sys.act_row_ptr[i + 1]; ++p)
            if (sys.col_idx[p] != i && (x -= sys.val_lo[p]) <= 0) {
                i = sys.col_idx[p];
                break;
            }
    }
    return best;
}

double affine_bias_upper(const ExploredSystem &sys, double T, uint32_t filter, double best, size_t &peak) {
    int n = sys.N, anchor = excursion_anchor(sys), blocks = (n + kBlockSize - 1) / kBlockSize;
    DeviceBuffer<int> rows(sys.act_row_ptr), cols(sys.col_idx);
    DeviceBuffer<double> lo(sys.val_lo), hi(sys.val_hi), bias(n), maxima(blocks), worst(1);
    DeviceBuffer<uint8_t> goal(sys.is_goal);
    DeviceBuffer<double2> a(n), b(n);
    CUDA_CHECK(cudaMemset(a.ptr, 0, n * sizeof(double2)));
    std::vector<double2> moments(n);
    std::vector<double> candidate(n);
    peak = std::max(peak, size_t(n) * 45 + size_t(blocks) * 8 + 12 + sys.col_idx.size() * 20);
    for (int sweep = 0; sweep < 8192; sweep += 512) {
        for (int k = 0; k < 512; ++k) {
            gpu::excursion_step<<<blocks, kBlockSize>>>(n, rows.ptr, cols.ptr, lo.ptr, goal.ptr, anchor, 1e-9,
                                                        a.ptr, b.ptr);
            std::swap(a.ptr, b.ptr);
        }
        CUDA_CHECK(cudaMemcpy(moments.data(), a.ptr, n * sizeof(double2), cudaMemcpyDeviceToHost));
        double flux = 0, duration = 1;
        for (int k = sys.act_row_ptr[anchor]; k < sys.act_row_ptr[anchor + 1]; ++k) {
            auto c = moments[sys.col_idx[k]];
            flux += sys.val_lo[k] * c.x;
            duration += sys.val_lo[k] * c.y;
        }
        double drift = flux / duration, offset = 0;
        for (int i = 0; i < n; ++i) {
            candidate[i] = moments[i].x - drift * moments[i].y;
            offset = std::max(offset, -candidate[i]);
        }
        for (double &x : candidate)
            x += offset;
        CUDA_CHECK(cudaMemcpy(bias.ptr, candidate.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        gpu::bias_residual<<<blocks, kBlockSize>>>(n, rows.ptr, cols.ptr, lo.ptr, hi.ptr, goal.ptr, bias.ptr,
                                                   maxima.ptr);
        gpu::reduce_max_scalar<<<1, kBlockSize>>>(blocks, maxima.ptr, worst.ptr);
        double residual;
        CUDA_CHECK(cudaMemcpy(&residual, worst.ptr, 8, cudaMemcpyDeviceToHost));
        RoundingGuard round(FE_UPWARD);
        double upper = add_ru(aggregate_init(sys.init_ids, candidate, filter, true), mul_ru(T, residual));
        if (std::isfinite(upper))
            best = std::min(best, upper);
    }
    return best;
}

// Enclose r(s,a) + sum_j w(s,a,j)(h(j)-h(s)). In continuous time the
// impulse reward already contains every rate-weighted destination, even j=s.
ExactInterval bias_row(const ExploredSystem& sys, int s, int a, const std::vector<double>& h) {
    auto r = interval_add({sys.state_rew_lo[s],sys.state_rew_hi[s]},
                          {sys.act_rew_lo[a],sys.act_rew_hi[a]});
    for (int p=sys.act_row_ptr[a]; p<sys.act_row_ptr[a+1]; ++p) {
        int j=sys.col_idx[p];
        if (j==s) continue;
        auto diff=interval_sub({h[j],h[j]}, {h[s],h[s]});
        r=interval_add(r,interval_mul({sys.val_lo[p],sys.val_hi[p]},diff));
    }
    if (!std::isfinite(r.lo) || !std::isfinite(r.hi) || r.lo>r.hi)
        throw std::runtime_error("nonfinite bias row");
    return r;
}

ExactInterval bias_bounds(const ExploredSystem& sys, bool maximize, const std::vector<double>& h) {
    ExactInterval bound{INFINITY,-INFINITY};
    for (int s=0; s<sys.N; ++s) {
        int first=sys.state_act_ptr[s];
        auto ext=bias_row(sys,s,first,h);
        for (int a=first+1; a<sys.state_act_ptr[s+1]; ++a) {
            auto r=bias_row(sys,s,a,h);
            ext.lo=maximize ? std::max(ext.lo,r.lo) : std::min(ext.lo,r.lo);
            ext.hi=maximize ? std::max(ext.hi,r.hi) : std::min(ext.hi,r.hi);
        }
        bound.lo=std::min(bound.lo,ext.lo);
        bound.hi=std::max(bound.hi,ext.hi);
    }
    return bound;
}

// Relative value iteration only proposes a bias. Replay on the original
// interval rows at geometrically spaced checkpoints also works for periodic
// discrete chains (the proposal uses a lazy step).
__global__ void relative_bias_step(int n,bool maximize,double step,const int* states,
        const int* rows,const int* cols,const double* rates,const double* reward,
        const double* bias,double* next) {
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if (s>=n) return;
    double best=maximize ? -INFINITY : INFINITY;
    for (int a=states[s]; a<states[s+1]; ++a) {
        double v=reward[a];
        for (int k=rows[a]; k<rows[a+1]; ++k) v+=rates[k]*(bias[cols[k]]-bias[s]);
        best=maximize ? fmax(best,v) : fmin(best,v);
    }
    next[s]=(bias[s]-bias[0])+step*best;
}

void sparse_bias(const QIRModel& m,const ExploredSystem& sys,double tol,SolveOutput& res) {
    int n=sys.N;
    double clock=1.;
    std::vector<double> reward(sys.M_act),h(n);
    for (int s=0; s<n; ++s) for (int a=sys.state_act_ptr[s];a<sys.state_act_ptr[s+1];++a) {
        double exit=0;
        for (int k=sys.act_row_ptr[a];k<sys.act_row_ptr[a+1];++k)
            if (sys.col_idx[k]!=s) exit+=sys.val_hi[k];
        clock=std::max(clock,exit);
        reward[a]=sys.act_rew_lo[a]+sys.state_rew_lo[s];
    }
    DeviceBuffer<int> states(sys.state_act_ptr),rows(sys.act_row_ptr),cols(sys.col_idx);
    DeviceBuffer<double> rates(sys.val_lo),r(reward),v(h),next(n);
    auto best=bias_bounds(sys,m.is_max,h);
    for (int batch=32;batch<=65536 && best.hi-best.lo>tol;batch*=2) {
        for (int iter=0;iter<batch;++iter) {
            relative_bias_step<<<(n+255)/256,256>>>(n,m.is_max,.95/clock,states.ptr,rows.ptr,
                cols.ptr,rates.ptr,r.ptr,v.ptr,next.ptr);
            std::swap(v.ptr,next.ptr);
        }
        CUDA_CHECK(cudaMemcpy(h.data(),v.ptr,n*sizeof(double),cudaMemcpyDeviceToHost));
        auto bound=bias_bounds(sys,m.is_max,h);
        best.lo=std::max(best.lo,bound.lo); best.hi=std::min(best.hi,bound.hi);
    }
    res.L=best.lo; res.U=best.hi; res.gap=res.U-res.L;
    res.certified=res.gap>=0 && res.gap<=tol;
    res.method="gpu_relative_iteration_directed_bias";
}

// The dense anchored Poisson solve only proposes a bias. The row checker
// alone determines the endpoints. A singular proposal leaves a valid zero bias.
void solve_bias(const QIRModel& m, const ExploredSystem& sys, double tol, SolveOutput& res) {
    const int n=sys.N;
    if (sys.has_esc) throw std::runtime_error("stationary projection has an open boundary");
    if (m.model_type!=MODEL_CTMC &&
        !std::all_of(sys.unit_mass.begin(),sys.unit_mass.end(),[](auto x){return x!=0;}))
        throw std::runtime_error("unproven discrete action mass");
    if (n>1000) {sparse_bias(m,sys,tol,res); return;}
    std::vector<double> h(n);
    std::vector<int> policy=sys.state_act_ptr;
    auto best=bias_bounds(sys,m.is_max,h);
    for (int it=0; it<100 && best.hi-best.lo>tol; ++it) {
        std::vector<long double> matrix(size_t(n)*(n+1));
        auto entry=[&](int i,int j)->long double& {return matrix[size_t(i)*(n+1)+j];};
        for (int s=0; s<n; ++s) {
            int a=policy[s];
            for (int k=sys.act_row_ptr[a]; k<sys.act_row_ptr[a+1]; ++k) {
                int j=sys.col_idx[k];
                if (j==s) continue;
                long double w=(static_cast<long double>(sys.val_lo[k])+sys.val_hi[k])/2;
                if (s) entry(s,s)+=w;
                if (j) entry(s,j)-=w;
            }
            entry(s,0)=1; // column zero is gain, h(0)=0
            entry(s,n)=sys.state_rew_lo[s]+sys.act_rew_lo[a];
        }
        bool singular=false;
        for (int j=0; j<n; ++j) {
            int pivot=j;
            for (int i=j+1; i<n; ++i) if (std::abs(entry(i,j))>std::abs(entry(pivot,j))) pivot=i;
            if (entry(pivot,j)==0) {singular=true; break;}
            if (pivot!=j) for (int k=j; k<=n; ++k) std::swap(entry(pivot,k),entry(j,k));
            for (int i=j+1; i<n; ++i) {
                if (!entry(i,j)) continue;
                long double f=entry(i,j)/entry(j,j);
                for (int k=j+1; k<=n; ++k) entry(i,k)-=f*entry(j,k);
            }
        }
        if (singular) break;
        for (int i=n-1; i>0; --i) {
            long double v=entry(i,n);
            for (int j=i+1; j<n; ++j) v-=entry(i,j)*h[j];
            h[i]=v/entry(i,i);
        }
        auto b=bias_bounds(sys,m.is_max,h);
        best.lo=std::max(best.lo,b.lo);
        best.hi=std::min(best.hi,b.hi);
        bool changed=false;
        for (int s=0; s<n; ++s) {
            int old=policy[s];
            auto val=bias_row(sys,s,old,h);
            for (int a=sys.state_act_ptr[s]; a<sys.state_act_ptr[s+1]; ++a) {
                auto v=bias_row(sys,s,a,h);
                if (m.is_max ? v.lo>val.hi : v.hi<val.lo) {val=v; policy[s]=a;}
            }
            changed|=old!=policy[s];
        }
        if (!changed) break;
    }
    res.L=best.lo; res.U=best.hi; res.gap=res.U-res.L;
    res.certified=res.gap>=0 && res.gap<=tol;
    res.method="directed_average_reward_bias";
}

auto uniformized_rows(const QIRModel& m, const ExploredSystem& sys, bool absorb_goal, bool absorb_unsafe) {
    const int N=sys.N;
    std::vector<int> rp(N + 1, 0), ci;
    std::vector<double> vlo, vhi;
    std::vector<double> r_eff_lo(N, 0.0), r_eff_hi(N, 0.0);
    ci.reserve(sys.nnz + N);
    vlo.reserve(sys.nnz + N);
    vhi.reserve(sys.nnz + N);

    // Compute exit rates & max exit rate for uniformization rate mu_int
    std::vector<double> exit_lo(N, 0.0), exit_hi(N, 0.0);
    double max_exit_hi = 0.0;
    for (int s = 0; s < N; ++s) {
        bool abs_s = (absorb_goal && sys.is_goal[s]) || (absorb_unsafe && !sys.is_safe[s]) || (s == sys.esc_id);
        if (abs_s) continue;
        int beg = sys.act_row_ptr[s], end = sys.act_row_ptr[s + 1];
        double el = 0.0, eh = 0.0;
        for (int p = beg; p < end; ++p) {
            if (sys.col_idx[p] == s) continue;
            { RoundingGuard g(FE_DOWNWARD); el = add_rd(el, sys.val_lo[p]); }
            { RoundingGuard g(FE_UPWARD); eh = add_ru(eh, sys.val_hi[p]); }
        }
        exit_lo[s] = el;
        exit_hi[s] = eh;
        if (eh > max_exit_hi) max_exit_hi = eh;
        if (m.prop_kind == PROP_EXP_CUM_TIME) {
            if (m.acc_mode == ACC_TIME) {
                r_eff_lo[s] = sys.state_rew_lo[s];
                r_eff_hi[s] = sys.state_rew_hi[s];
            } else if (m.acc_mode == ACC_STEPS) {
                r_eff_lo[s] = sys.act_rew_lo[s];
                r_eff_hi[s] = sys.act_rew_hi[s];
            }
        }
    }
    double mu_int = std::max(1.0, std::ceil(max_exit_hi));
    for (int s = 0; s < N; ++s) {
        bool abs_s = (absorb_goal && sys.is_goal[s]) || (absorb_unsafe && !sys.is_safe[s]) || (s == sys.esc_id);
        if (abs_s) {
            ci.push_back(s);
            vlo.push_back(1.0);
            vhi.push_back(1.0);
            rp[s + 1] = static_cast<int>(ci.size());
            continue;
        }
        int beg = sys.act_row_ptr[s], end = sys.act_row_ptr[s + 1];
        const auto exit_fraction = interval_div({exit_lo[s], exit_hi[s]}, {mu_int, mu_int});
        const auto diagonal = interval_sub({1.0, 1.0}, exit_fraction);
        const double d_lo = std::max(0.0, diagonal.lo);
        const double d_hi = std::min(1.0, diagonal.hi);
        for (int p = beg; p < end; ++p) {
            int col = sys.col_idx[p];
            if (col == s) continue;
            double pl, ph;
            { RoundingGuard g(FE_DOWNWARD); pl = div_rd(sys.val_lo[p], mu_int); }
            { RoundingGuard g(FE_UPWARD); ph = div_ru(sys.val_hi[p], mu_int); }
            ci.push_back(col);
            vlo.push_back(pl);
            vhi.push_back(ph);
        }
        ci.push_back(s);
        vlo.push_back(d_lo);
        vhi.push_back(d_hi);
        rp[s + 1] = static_cast<int>(ci.size());
    }
    std::fprintf(stderr, "CTMC N=%d nnz=%zu mu=%.17g T=%.17g muT=%.17g\n", N, ci.size(), mu_int,
                 m.t_hi_intv_hi, mu_int * m.t_hi_intv_hi);
    return std::make_tuple(mu_int, std::move(rp), std::move(ci), std::move(vlo), std::move(vhi), std::move(r_eff_lo), std::move(r_eff_hi));
}

// Solve backwards across a change of projection. ESC in the first slab
// remains an exit even if the later box would have admitted that state.
SolveOutput projection_pair(const QIRModel& model, int prefix_cap, int64_t cap, bool half_prefix) {
    if (model.model_type!=MODEL_CTMC || model.prop_kind!=PROP_PROB_TIME_BOUNDED ||
        !model.use_var_bounds || model.has_time_lower || model.n_init!=1 || prefix_cap<0)
        throw std::runtime_error("unsupported changing projection");
    auto t0=std::chrono::steady_clock::now();
    QIRModel early=model;
    for (auto& v:early.vars) v.hi=std::min<int64_t>(v.hi,prefix_cap);
    for (unsigned i=0; i<early.n_vars; ++i)
        if (early.init_states[i]<early.vars[i].lo || early.init_states[i]>early.vars[i].hi)
            throw std::runtime_error("initial valuation outside first projection");
    std::vector<int32_t> large_states, small_states;
    auto large=explore_qir(model,cap,false,&large_states);
    auto small=explore_qir(early,cap,false,&small_states);
    // Unique mixed-radix IDs use the *same* enclosing box on both slabs.
    auto key=[&](const int32_t* state) {
        uint64_t id=0;
        for (unsigned i=0; i<model.n_vars; ++i) {
            const auto& v=model.vars[i];
            if (!v.is_bounded || v.lo<INT32_MIN || v.hi>INT32_MAX ||
                state[i]<v.lo || state[i]>v.hi) throw std::runtime_error("invalid finite box");
            uint64_t radix=v.hi-v.lo+1, digit=state[i]-v.lo;
            if (id>(UINT64_MAX-digit)/radix) throw std::runtime_error("projection key overflow");
            id=id*radix+digit;
        }
        return id;
    };
    std::unordered_map<uint64_t,int> lookup;
    for (int i=0; i<large.N_model; ++i) lookup.emplace(key(&large_states[size_t(i)*model.n_vars]),i);
    std::vector<int> transfer(small.N_model);
    for (int i=0; i<small.N_model; ++i) transfer[i]=lookup.at(key(&small_states[size_t(i)*model.n_vars]));
    auto t1=std::chrono::steady_clock::now();
    size_t peak=0;
    auto slab=[&](const ExploredSystem& sys, ExactInterval time, std::vector<double>& gl,
                  std::vector<double>& gu,std::vector<double>& el,std::vector<double>& eu) {
        auto [mu,rp,ci,vl,vh,rl,rh]=uniformized_rows(model,sys,true,true);
        auto evolve=[&](std::vector<double>& l,std::vector<double>& u) {
            std::vector<double> ol,ou;
            double tail=0;
            gpu_run_ctmc_unif(sys.N,ci.size(),rp,ci,vl,vh,mu,time,l,u,ol,ou,tail,peak);
            for (double& x:ou) x=std::min(1.,interval_add({x,x},{tail,tail}).hi);
            l.swap(ol); u.swap(ou);
        };
        evolve(gl,gu); evolve(el,eu);
    };
    auto initial=[&](const ExploredSystem& sys,bool escape) {
        std::vector<double> v(sys.N);
        for (int i=0;i<sys.N;++i) v[i]=escape ? i==sys.esc_id : sys.is_goal[i];
        return v;
    };
    auto gl=initial(large,false),gu=gl,el=initial(large,true),eu=el;
    ExactInterval T{model.t_hi_intv_lo,model.t_hi_intv_hi};
    double fraction=half_prefix ? .5 : .25;
    slab(large,interval_mul(T,{1.-fraction,1.-fraction}),gl,gu,el,eu);
    auto project=[&](std::vector<double>& v,bool escape) {
        auto w=initial(small,escape);
        for (int i=0;i<small.N_model;++i) {
            if (!small.is_goal[i] && small.is_safe[i]) w[i]=v[transfer[i]];
        }
        v.swap(w);
    };
    project(gl,false); project(gu,false); project(el,true); project(eu,true);
    slab(small,interval_mul(T,{fraction,fraction}),gl,gu,el,eu);
    int s=small.init_ids.front();
    SolveOutput res;
    res.L=gl[s]; res.U=std::min(1.,interval_add({gu[s],gu[s]},{eu[s],eu[s]}).hi);
    res.gap=res.U-res.L; res.L_esc=el[s]; res.U_esc=eu[s];
    res.certified=res.L<=res.U && res.L_esc<=res.U_esc;
    res.method="two_projection_first_exit"; res.states=large.N_model;
    res.transitions=large.nnz; res.actions=large.M_act;
    res.mem_mb=peak/(1024.*1024.);
    res.t_explore_s=std::chrono::duration<double>(t1-t0).count();
    res.t_solve_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t1).count();
    res.t_total_s=res.t_solve_s+res.t_explore_s;
    return res;
}

SolveOutput solve_qir(const QIRModel& m, int64_t max_states, int max_iter, double tol, bool full_exploration) {
    const auto t0 = std::chrono::steady_clock::now();
    ExploredSystem sys = explore_qir(m, max_states, full_exploration);
    const auto t1 = std::chrono::steady_clock::now();

    SolveOutput res;
    res.states = sys.N_model;
    res.transitions = sys.nnz;
    res.actions = sys.M_act;
    size_t peak_bytes = 0;

    // -----------------------------------------------------------------
    // Case A: CTMC transient properties (uniformization)
    // -----------------------------------------------------------------
    if (m.prop_kind == PROP_STEADY) {
        solve_bias(m,sys,tol,res);
        if (sys.N>1000) peak_bytes=size_t(sys.nnz)*12 + size_t(sys.N)*20 + size_t(sys.M_act)*12 + 8;
    } else if (m.model_type == MODEL_CTMC &&
        (m.prop_kind == PROP_KILLED_PREFIX || m.prop_kind == PROP_PROB_TIME_BOUNDED || m.prop_kind == PROP_EXP_TIME_INSTANT || m.prop_kind == PROP_EXP_CUM_TIME)) {
        const int N = sys.N;

        auto build_unif_P = [&](bool goal, bool unsafe) { return uniformized_rows(m,sys,goal,unsafe); };

        if (m.prop_kind == PROP_KILLED_PREFIX) {
            // Prove a qualitative unbounded suffix. Every reachable live state
            // must have a strictly positive path to a goal, and no transition
            // may escape to an unsafe nongoal. Finiteness then gives a.s. hit.
            if (sys.has_esc) throw std::runtime_error("open suffix");
            std::vector<std::vector<int>> predecessors(N);
            std::vector<int> reached;
            auto good=sys.is_goal;
            for (int i=0; i<N; ++i) {
                if (good[i]) reached.push_back(i);
                else if (sys.is_safe[i]) {
                    for (int k=sys.act_row_ptr[i]; k<sys.act_row_ptr[i+1]; ++k) {
                        int j=sys.col_idx[k];
                        if (!sys.is_goal[j] && !sys.is_safe[j] && sys.val_hi[k]>0)
                            throw std::runtime_error("mixed suffix requires numeric tail");
                        if (sys.val_lo[k]>0) predecessors[j].push_back(i);
                    }
                }
            }
            for (size_t k=0; k<reached.size(); ++k)
                for (int i: predecessors[reached[k]]) if (!good[i]) {good[i]=1; reached.push_back(i);}
            std::vector<double> terminal(N);
            for (int i=0; i<N; ++i) {
                if (sys.is_safe[i] && !good[i]) throw std::runtime_error("unproved suffix progress");
                terminal[i]=good[i] && (!m.has_time_lower || sys.is_safe[i]);
            }
            std::vector<double> lo=terminal, hi=terminal;
            double tail=0;
            if (m.has_time_lower) {
                auto [mu,rp,ci,vl,vh,rl,rh]=build_unif_P(false,true);
                ExactInterval t{std::max(0.,std::nextafter(m.time_lo,-INFINITY)), std::nextafter(m.time_lo,INFINITY)};
                gpu_run_ctmc_unif(N,ci.size(),rp,ci,vl,vh,mu,t,terminal,terminal,lo,hi,tail,peak_bytes);
                for (int i=0; i<N; ++i) {
                    hi[i]=sys.is_safe[i] ? std::min(1.,interval_add({hi[i],hi[i]},{tail,tail}).hi) : 0.;
                    if (!sys.is_safe[i]) lo[i]=0.;
                }
            }
            res.L=aggregate_init(sys.init_ids,lo,m.filter_op,false);
            res.U=aggregate_init(sys.init_ids,hi,m.filter_op,true);
            res.gap=res.U-res.L; res.certified=res.gap>=0 && res.gap<=tol;
            res.method="killed_prefix_qualitative_suffix";
        } else if (m.prop_kind == PROP_PROB_TIME_BOUNDED) {
            if (!m.has_time_lower) {
                auto [mu_int, rp, ci, vlo, vhi, rlo_u, rhi_u] = build_unif_P(true, true);
                double upper = 1;
                const bool stiff_reach = !sys.has_esc && mu_int * m.t_hi_intv_hi > 500000;
                if (stiff_reach)
                    upper = affine_bias_upper(sys, m.t_hi_intv_hi, m.filter_op, upper, peak_bytes);
                if (stiff_reach && upper <= tol) {
                    res.U = upper;
                    res.certified = true;
                    res.L = slow_clock_lower(sys, {m.t_hi_intv_lo, m.t_hi_intv_hi}, m.filter_op, peak_bytes);
                    if (!(res.L <= res.U))
                        throw std::runtime_error("inconsistent CTMC clock certificates");
                    res.gap = res.U - res.L;
                    res.method = "gpu_ctmc_clock_lower_affine_upper";
                } else {
                    std::vector<double> v0_lo(N, 0.0), v0_hi(N, 0.0), out_lo, out_hi;
                    for (int s = 0; s < N; ++s) {
                        if (sys.is_goal[s])
                            v0_lo[s] = v0_hi[s] = 1.0;
                    }
                    double r_cum = 0.0;
                    gpu_run_ctmc_unif(N, static_cast<int>(ci.size()), rp, ci, vlo, vhi, mu_int,
                                      {m.t_hi_intv_lo, m.t_hi_intv_hi}, v0_lo, v0_hi, out_lo, out_hi, r_cum,
                                      peak_bytes);
                    double l_goal = aggregate_init(sys.init_ids, out_lo, m.filter_op, false);
                    double u_goal = aggregate_init(sys.init_ids, out_hi, m.filter_op, true);
                    {
                        RoundingGuard g(FE_UPWARD);
                        u_goal = add_ru(u_goal, r_cum);
                    }
                    if (sys.has_esc) {
                        std::vector<double> esc0(N, 0.0), elo, ehi;
                        esc0[sys.esc_id] = 1.0;
                        double r_cum_e = 0.0;
                        gpu_run_ctmc_unif(N, static_cast<int>(ci.size()), rp, ci, vlo, vhi, mu_int,
                                          {m.t_hi_intv_lo, m.t_hi_intv_hi}, esc0, esc0, elo, ehi, r_cum_e,
                                          peak_bytes);
                        res.L_esc = aggregate_init(sys.init_ids, elo, m.filter_op, false);
                        res.U_esc = aggregate_init(sys.init_ids, ehi, m.filter_op, true);
                        {
                            RoundingGuard g(FE_UPWARD);
                            res.U_esc = std::min(1.0, add_ru(res.U_esc, r_cum_e));
                        }
                        {
                            RoundingGuard g(FE_UPWARD);
                            u_goal = std::min(1.0, add_ru(u_goal, res.U_esc));
                        }
                    } else {
                        u_goal = std::min(1.0, u_goal);
                    }
                    res.L = std::max(0.0, l_goal);
                    res.U = u_goal;
                    res.gap = res.U - res.L;
                    res.certified = (res.L <= res.U);
                    res.method = sys.has_esc ? "gpu_ctmc_unif_inf_trunc" : "gpu_ctmc_unif";
                }
            } else {
                // Two-phase [t_lo, t_hi]
                // QIR stores the lower time endpoint as its nearest binary64.
                // Enclose it before differencing the two (possibly correlated) times.
                ExactInterval first{std::max(0.0, std::nextafter(m.time_lo, -INFINITY)),
                                    std::nextafter(m.time_lo, INFINITY)};
                auto remaining = interval_sub({m.t_hi_intv_lo, m.t_hi_intv_hi}, first);
                remaining.lo = std::max(0.0, remaining.lo);
                remaining.hi = std::max(0.0, remaining.hi);
                std::vector<double> vmid_lo(N, 0.0), vmid_hi(N, 0.0);
                for (int s = 0; s < N; ++s) {
                    if (sys.is_goal[s]) vmid_lo[s] = vmid_hi[s] = 1.0;
                }
                if (remaining.hi > 0.0) {
                    auto [mu2, rp2, ci2, vlo2, vhi2, _a, _b] = build_unif_P(true, true);
                    double rc2 = 0.0;
                    std::vector<double> ml, mh;
                    gpu_run_ctmc_unif(N, static_cast<int>(ci2.size()), rp2, ci2, vlo2, vhi2,
                                      mu2, remaining, vmid_lo, vmid_hi, ml, mh, rc2, peak_bytes);
                    vmid_lo = std::move(ml);
                    vmid_hi = std::move(mh);
                    { RoundingGuard g(FE_UPWARD); for (double& x : vmid_hi) x = std::min(1.0, add_ru(x, rc2)); }
                }
                auto [mu1, rp1, ci1, vlo1, vhi1, _c, _d] = build_unif_P(false, true);
                std::vector<double> out_lo, out_hi;
                double rc1 = 0.0;
                gpu_run_ctmc_unif(N, static_cast<int>(ci1.size()), rp1, ci1, vlo1, vhi1,
                                  mu1, first, vmid_lo, vmid_hi, out_lo, out_hi, rc1, peak_bytes);
                res.L = std::max(0.0, aggregate_init(sys.init_ids, out_lo, m.filter_op, false));
                res.U = aggregate_init(sys.init_ids, out_hi, m.filter_op, true);
                { RoundingGuard g(FE_UPWARD); res.U = std::min(1.0, add_ru(res.U, rc1)); }
                res.gap = res.U - res.L;
                res.certified = (res.L <= res.U);
                res.method = "gpu_ctmc_unif_2phase";
            }
        } else if (m.prop_kind == PROP_EXP_TIME_INSTANT) {
            auto [mu_int, rp, ci, vlo, vhi, _a, _b] = build_unif_P(false, false);
            std::vector<double> out_lo, out_hi;
            double rc = 0.0;
            if (!(mu_int * m.t_hi_intv_hi > 50000 && N > 500000 && !sys.has_esc &&
                  m.t_hi_intv_lo == m.t_hi_intv_hi &&
                  polynomial_transient(sys, m.t_hi_intv_hi, tol, m.filter_op, rp, ci, vlo, vhi, mu_int, res,
                                       peak_bytes))) {
                gpu_run_ctmc_unif(N, static_cast<int>(ci.size()), rp, ci, vlo, vhi, mu_int,
                                  {m.t_hi_intv_lo, m.t_hi_intv_hi}, sys.state_rew_lo, sys.state_rew_hi,
                                  out_lo, out_hi, rc, peak_bytes);
                res.L = aggregate_init(sys.init_ids, out_lo, m.filter_op, false);
                res.U = aggregate_init(sys.init_ids, out_hi, m.filter_op, true);
                {
                    RoundingGuard g(FE_UPWARD);
                    res.U = add_ru(res.U, rc);
                }
                res.gap = res.U - res.L;
                res.certified = (res.L <= res.U);
                res.method = "gpu_ctmc_unif_exp_instant";
            }
        } else {
            // PROP_EXP_CUM_TIME
            bool has_reach = false;
            for (uint8_t g : sys.is_goal) if (g) { has_reach = true; break; }
            auto [mu_int, rp, ci, vlo, vhi, r_eff_lo, r_eff_hi] = build_unif_P(has_reach, false);
            std::vector<double> out_lo, out_hi;
            gpu_run_ctmc_cum_rew(N, static_cast<int>(ci.size()), rp, ci, vlo, vhi,
                                 mu_int, {m.t_hi_intv_lo, m.t_hi_intv_hi},
                                 r_eff_lo, r_eff_hi, out_lo, out_hi, peak_bytes);
            res.L = aggregate_init(sys.init_ids, out_lo, m.filter_op, false);
            res.U = aggregate_init(sys.init_ids, out_hi, m.filter_op, true);
            res.gap = res.U - res.L;
            res.certified = (res.L <= res.U);
            res.method = "gpu_ctmc_unif_cum_rew";
        }
    } else {
        // -----------------------------------------------------------------
        // Case B: DTMC / CTMC-embedded / MDP (step-bounded, unbounded reach, unbounded exp reward)
        // -----------------------------------------------------------------
        const int N = sys.N;
        const int M_act = sys.M_act;
        std::vector<int> act_row_ptr = sys.act_row_ptr;
        std::vector<int> state_act_ptr = sys.state_act_ptr;
        std::vector<int> col_idx = sys.col_idx;
        std::vector<double> val_lo = sys.val_lo;
        std::vector<double> val_hi = sys.val_hi;
        std::vector<double> act_rew_lo = sys.act_rew_lo;
        std::vector<double> act_rew_hi = sys.act_rew_hi;

        // If CTMC unbounded / step-bounded, embed CTMC Q -> discrete-time P_ij = Q_ij / exit_i
        // and rescale state reward r_i -> r_i / exit_i + sum Q_{ij} erew / exit_i.
        if (m.model_type == MODEL_CTMC) {
            for (int s = 0; s < N; ++s) {
                int beg = act_row_ptr[s], end = act_row_ptr[s + 1];
                double el = 0.0, eh = 0.0;
                for (int p = beg; p < end; ++p) {
                    if (col_idx[p] == s) continue;
                    { RoundingGuard g(FE_DOWNWARD); el = add_rd(el, val_lo[p]); }
                    { RoundingGuard g(FE_UPWARD); eh = add_ru(eh, val_hi[p]); }
                }
                if (eh <= 0.0 || sys.is_goal[s]) {
                    // Self-loop prob 1, 0 reward
                    for (int p = beg; p < end; ++p) { val_lo[p] = 0.0; val_hi[p] = 0.0; }
                    if (beg < end) { col_idx[beg] = s; val_lo[beg] = 1.0; val_hi[beg] = 1.0; }
                    act_rew_lo[s] = 0.0;
                    act_rew_hi[s] = 0.0;
                } else {
                    for (int p = beg; p < end; ++p) {
                        if (col_idx[p] == s) { val_lo[p] = 0.0; val_hi[p] = 0.0; continue; }
                        double pl, ph;
                        { RoundingGuard g(FE_DOWNWARD); pl = div_rd(val_lo[p], eh); }
                        { RoundingGuard g(FE_UPWARD); ph = div_ru(val_hi[p], el); }
                        val_lo[p] = pl;
                        val_hi[p] = std::min(1.0, ph);
                    }
                    ExactInterval sr = {sys.state_rew_lo[s], sys.state_rew_hi[s]};
                    ExactInterval er = {act_rew_lo[s], act_rew_hi[s]};
                    ExactInterval tot = interval_add(sr, er);
                    ExactInterval scaled = interval_div(tot, {el, eh});
                    act_rew_lo[s] = scaled.lo;
                    act_rew_hi[s] = scaled.hi;
                }
            }
        } else if (m.prop_kind == PROP_EXP_REACH || m.prop_kind == PROP_EXP_STEP_INSTANT) {
            // DTMC / MDP immediate action reward: act_rew + state_rew (for ACC_EXIT or constant exp)
            for (int s = 0; s < N; ++s) {
                for (int a = state_act_ptr[s]; a < state_act_ptr[s + 1]; ++a) {
                    ExactInterval ar = interval_add({act_rew_lo[a], act_rew_hi[a]},
                                                    {sys.state_rew_lo[s], sys.state_rew_hi[s]});
                    act_rew_lo[a] = ar.lo;
                    act_rew_hi[a] = ar.hi;
                }
            }
        }

        if (m.prop_kind == PROP_PROB_STEP_BOUNDED) {
            std::vector<uint8_t> flags(N, 0);
            std::vector<double> vfix(N, 0.0), l0(N, 0.0), u0(N, 0.0), ol, oh;
            for (int s = 0; s < N; ++s) {
                if (sys.is_goal[s]) { flags[s] = 1; vfix[s] = 1.0; l0[s] = 1.0; u0[s] = 1.0; }
                else if (!sys.is_safe[s]) { flags[s] = 1; vfix[s] = 0.0; }
            }
            gpu_run_mdp_interval(N, M_act, static_cast<int>(col_idx.size()), m.is_max != 0, true,
                                 sys.unit_mass, state_act_ptr, act_row_ptr, col_idx, val_lo, val_hi,
                                 std::vector<double>(M_act, 0.0), std::vector<double>(M_act, 0.0),
                                 flags, vfix, l0, u0, true, static_cast<int>(m.step_bound),
                                 false, tol, ol, oh, res.certified, res.method, peak_bytes);
            res.L = aggregate_init(sys.init_ids, ol, m.filter_op, false);
            res.U = aggregate_init(sys.init_ids, oh, m.filter_op, true);
            res.gap = res.U - res.L;
        } else if (m.prop_kind == PROP_EXP_STEP_INSTANT) {
            std::vector<uint8_t> flags(N, 0);
            std::vector<double> vfix(N, 0.0), z(N, 0.0), ol, oh;
            gpu_run_mdp_interval(N, M_act, static_cast<int>(col_idx.size()), m.is_max != 0, false,
                                 sys.unit_mass, state_act_ptr, act_row_ptr, col_idx, val_lo, val_hi,
                                 act_rew_lo, act_rew_hi, flags, vfix, z, z,
                                 true, static_cast<int>(m.step_bound),
                                 false, tol, ol, oh, res.certified, res.method, peak_bytes);
            res.L = aggregate_init(sys.init_ids, ol, m.filter_op, false);
            res.U = aggregate_init(sys.init_ids, oh, m.filter_op, true);
            res.gap = res.U - res.L;
        } else if (m.prop_kind == PROP_PROB_UNBOUNDED) {
            ReverseGraph rg = build_reverse_graph(N, M_act, state_act_ptr, act_row_ptr, col_idx);
            std::vector<uint8_t> in_yes, in_no;
            compute_reach_sets(N, M_act, m.is_max != 0, state_act_ptr, act_row_ptr, col_idx,
                               sys.is_goal, sys.is_safe, rg, in_yes, in_no);

            bool do_mec = (m.model_type == MODEL_MDP && m.is_max != 0);
            MDPProblem mp = collapse_mecs_and_build_mdp(N, M_act, do_mec,
                                                        state_act_ptr, act_row_ptr, col_idx, val_lo, val_hi,
                                                        sys.unit_mass, in_yes, in_no);
            std::vector<double> l0(mp.N, 0.0), u0(mp.N, 1.0), ol, oh;
            for (int s = 0; s < mp.N; ++s) {
                if (mp.flags[s] & 1) { l0[s] = u0[s] = mp.v_fixed[s]; }
            }
            gpu_run_mdp_interval(mp.N, mp.M_act, mp.nnz, m.is_max != 0, true,
                                 mp.unit_mass, mp.state_act_ptr, mp.act_row_ptr, mp.col_idx, mp.val_lo, mp.val_hi,
                                 mp.act_rew_lo, mp.act_rew_hi, mp.flags, mp.v_fixed, l0, u0,
                                 false, max_iter, false, tol, ol, oh, res.certified, res.method, peak_bytes);
            std::vector<int> mapped_inits;
            for (int iid : sys.init_ids) mapped_inits.push_back(mp.map_state[iid]);
            res.L = aggregate_init(mapped_inits, ol, m.filter_op, false);
            res.U = aggregate_init(mapped_inits, oh, m.filter_op, true);
            res.gap = res.U - res.L;
            double rel_gap = res.gap / std::max(1.0, std::fabs(res.U));
            if (mp.M_act == mp.N && mp.N <= 1024 && (!res.certified || rel_gap > tol)) {
                std::vector<double> lu_lo, lu_hi;
                std::string lu_method;
                if (certify_stiff_dtmc_lu(mp.N, mp.M_act, true, mp.unit_mass, lu_method,
                                          mp.state_act_ptr, mp.act_row_ptr, mp.col_idx,
                                          mp.val_lo, mp.val_hi, mp.act_rew_lo, mp.act_rew_hi,
                                          mp.flags, mp.v_fixed, lu_lo, lu_hi)) {
                    double lu_L = aggregate_init(mapped_inits, lu_lo, m.filter_op, false);
                    double lu_U = aggregate_init(mapped_inits, lu_hi, m.filter_op, true);
                    if (!res.certified || (lu_U - lu_L) < res.gap) {
                        res.L = lu_L;
                        res.U = lu_U;
                        res.gap = res.U - res.L;
                        res.certified = true;
                        res.method = lu_method;
                    }
                }
            }
        } else {
            // PROP_EXP_REACH: verify Prob1 first, then downward VI + GPU OVI inductive upper certificate!
            ReverseGraph rg = build_reverse_graph(N, M_act, state_act_ptr, act_row_ptr, col_idx);
            std::vector<uint8_t> prob1 = compute_prob1_for_exp(N, M_act, m.is_max != 0,
                                                               state_act_ptr, act_row_ptr, col_idx, sys.is_goal, rg);
            bool any_inf = false;
            for (int iid : sys.init_ids) if (!prob1[iid]) { any_inf = true; break; }
            if (any_inf) {
                res.is_inf = true;
                res.L = std::numeric_limits<double>::infinity();
                res.U = std::numeric_limits<double>::infinity();
                res.gap = 0.0;
                res.certified = true;
                res.method = "graph_prob1_inf";
            } else {
                std::vector<uint8_t> flags(N, 0);
                std::vector<double> vfix(N, 0.0), z(N, 0.0), ol, oh;
                for (int s = 0; s < N; ++s) {
                    if (sys.is_goal[s]) { flags[s] = 1; vfix[s] = 0.0; }
                }
                gpu_run_mdp_interval(N, M_act, static_cast<int>(col_idx.size()), m.is_max != 0, false,
                                     sys.unit_mass, state_act_ptr, act_row_ptr, col_idx, val_lo, val_hi,
                                     act_rew_lo, act_rew_hi, flags, vfix, z, z,
                                     false, max_iter, true, tol, ol, oh, res.certified, res.method, peak_bytes,
                                     m.model_type == MODEL_MDP && m.is_max);
                res.L = aggregate_init(sys.init_ids, ol, m.filter_op, false);
                res.U = aggregate_init(sys.init_ids, oh, m.filter_op, true);
                res.gap = std::isinf(res.U) ? std::numeric_limits<double>::infinity() : (res.U - res.L);
                double rel_gap = std::isinf(res.U) ? std::numeric_limits<double>::infinity()
                                                   : (res.gap / std::max(1.0, std::fabs(res.U)));
                if (M_act == N && N <= 1024 && (!res.certified || rel_gap > tol)) {
                    std::vector<uint8_t> lu_flags = flags;
                    std::vector<double> lu_vfix = vfix;
                    bool safe_prob1_closed = true;
                    for (int s = 0; s < N; ++s) {
                        if (!prob1[s]) { lu_flags[s] = 1; lu_vfix[s] = 0.0; }
                    }
                    for (int s = 0; s < N && safe_prob1_closed; ++s) {
                        if (!(lu_flags[s] & 1)) {
                            int a = state_act_ptr[s];
                            for (int p = act_row_ptr[a]; p < act_row_ptr[a + 1]; ++p) {
                                if (!prob1[col_idx[p]] && val_hi[p] > 0.0) {
                                    safe_prob1_closed = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (safe_prob1_closed) {
                        std::vector<double> lu_lo, lu_hi;
                        std::string lu_method;
                        if (certify_stiff_dtmc_lu(N, M_act, false, sys.unit_mass, lu_method,
                                                  state_act_ptr, act_row_ptr, col_idx,
                                                  val_lo, val_hi, act_rew_lo, act_rew_hi,
                                                  lu_flags, lu_vfix, lu_lo, lu_hi)) {
                            double lu_L = aggregate_init(sys.init_ids, lu_lo, m.filter_op, false);
                            double lu_U = aggregate_init(sys.init_ids, lu_hi, m.filter_op, true);
                            if (!res.certified || std::isinf(res.U) || (lu_U - lu_L) < res.gap) {
                                res.L = lu_L;
                                res.U = lu_U;
                                res.gap = res.U - res.L;
                                res.certified = true;
                                res.method = lu_method;
                            }
                        }
                    }
                }
            }
        }
    }

    const auto t2 = std::chrono::steady_clock::now();
    res.t_explore_s = std::chrono::duration<double>(t1 - t0).count();
    res.t_solve_s = std::chrono::duration<double>(t2 - t1).count();
    res.t_total_s = std::chrono::duration<double>(t2 - t0).count();
    res.mem_mb = static_cast<double>(peak_bytes) / (1024.0 * 1024.0);
    return res;
}

// Indices below site i encode input bits; the remaining indices encode output
// bits. Split the wraparound input bit into two slices until the last site.
template<bool Upper>
__global__ void ring_factor(int n, int i, const double* input, double* output) {
    int count=1<<n, t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=2*count) return;
    int s=t&(count-1), wrap=t>>n, bit=1<<i;
    int predecessor=i ? (s>>(i-1))&1 : wrap;
    const double* slice=input + (i ? wrap*count : 0);
    double value;
    if (!!(s&bit)==predecessor) {
        double a=slice[s&~bit], b=slice[s|bit];
        value=Upper ? __dmul_ru(.5,__dadd_ru(a,b)) : __dmul_rd(.5,__dadd_rd(a,b));
    } else value=slice[(s&~bit)|(predecessor<<i)];
    output[t]=value;
}

template<bool Upper>
__global__ void ring_stop(int n, const double* slices, double* output) {
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if (s>=(1<<n)) return;
    int wrap=s>>(n-1), rotated=((s<<1)|wrap)&((1<<n)-1);
    double v=slices[(wrap<<n)+s];
    output[s]=__popc(s^rotated)==n-1 ? 0. : (Upper ? __dadd_ru(1.,v) : __dadd_rd(1.,v));
}

template<bool Upper>
void ring_step(int n, double* v, double* a, double* b, double* out) {
    int blocks=((2<<n)+255)/256;
    for (int i=0; i<n; ++i) {
        ring_factor<Upper><<<blocks,256>>>(n,i,i ? b : v,a);
        std::swap(a,b);
    }
    ring_stop<Upper><<<((1<<n)+255)/256,256>>>(n,b,out);
    CUDA_CHECK(cudaGetLastError());
}

// On the closed one/three-token subset, propose the rational potential
// 4abc/n from the three cyclic gap lengths. Check its Poisson equation over
// all eight coin outcomes at every three-token valuation before using it.
int ring_numerator(int s,int n) {
    int mask=(1<<n)-1, rotate=((s<<1)|(s>>(n-1)))&mask;
    unsigned tokens=mask^(s^rotate);
    int count=std::popcount(tokens);
    if (count==1) return 0;
    if (count!=3) return -1;
    int i=std::countr_zero(tokens); tokens&=tokens-1;
    int j=std::countr_zero(tokens); tokens&=tokens-1;
    int k=std::countr_zero(tokens);
    return 4*(j-i)*(k-j)*(n-k+i);
}

int exact_ring_subset(int n, const std::vector<double>& lower, double defect, int corrupt_state=-1) {
    int mask=(1<<n)-1, best=0;
    double others=0;
    for (int s=0;s<=mask;++s) {
        int v=ring_numerator(s,n);
        if (v==0) continue;
        if (v<0) {others=std::max(others,lower[s]); continue;}
        int rot=((s<<1)|(s>>(n-1)))&mask, tokens=mask^(s^rot);
        int sum=0;
        for (int sub=tokens;;sub=(sub-1)&tokens) {
            int next=(rot&~tokens)|sub;
            int w=ring_numerator(next,n);
            if (w<0) throw std::runtime_error("three-token set not closed");
            sum+=w;
            if (!sub) break;
        }
        if (s==corrupt_state) ++v;
        if (8*v!=8*n+sum) throw std::runtime_error("inexact three-token potential");
        best=std::max(best,v);
    }
    auto upper=interval_div({others,others},interval_sub({1.,1.},{defect,defect}));
    return interval_mul(upper,{double(n),double(n)}).hi<=best ? best : 0;
}

SolveOutput solve_ring(int n) {
    if (n<3 || n>21 || !(n%2)) throw std::runtime_error("invalid ring size");
    auto start=std::chrono::steady_clock::now();
    int N=1<<n;
    DeviceBuffer<double> v(N), next(N), a(2*N), b(2*N);
    CUDA_CHECK(cudaMemset(v.ptr,0,N*sizeof(double)));
    std::vector<double> lower(N), image(N);
    SolveOutput res;
    for (int iter=1; iter<=4096; ++iter) {
        ring_step<false>(n,v.ptr,a.ptr,b.ptr,next.ptr);
        std::swap(v.ptr,next.ptr);
        if (iter%32) continue;
        ring_step<true>(n,v.ptr,a.ptr,b.ptr,next.ptr);
        CUDA_CHECK(cudaMemcpy(lower.data(),v.ptr,N*sizeof(double),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(image.data(),next.ptr,N*sizeof(double),cudaMemcpyDeviceToHost));
        double defect=0.;
        {
            RoundingGuard guard(FE_UPWARD);
            for (int i=0; i<N; ++i) defect=std::max(defect,sub_ru(image[i],lower[i]));
        }
        if (defect>=1) continue;
        res.L=*std::max_element(lower.begin(),lower.end());
        res.U=interval_div({res.L,res.L},interval_sub({1.,1.},{defect,defect})).hi;
        res.gap=res.U-res.L;
        if (res.gap<=1e-8) {
            int num=exact_ring_subset(n,lower,defect);
            if (num) {
                auto exact=interval_div({double(num),double(num)},{double(n),double(n)});
                res.L=exact.lo; res.U=exact.hi; res.gap=res.U-res.L;
                res.rational_num=num; res.rational_den=n;
            }
            res.certified=true; break;
        }
    }
    res.method="fair_ring_factored_stopped_expectation";
    res.states=N; res.actions=N;
    res.t_solve_s=res.t_total_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    res.mem_mb=6.*N*sizeof(double)/(1024*1024);
    return res;
}

// Compare every basis column of the tensor product to the fully explored QIR.
void check_ring_rows(const QIRModel& m) {
    const int n=m.n_vars,N=1<<3;
    if (n!=3 || m.n_init!=N || m.model_type!=MODEL_DTMC)
        throw std::runtime_error("expected three-bit cross-check");
    auto sys=explore_qir(m,N,true);
    if (sys.N!=N || sys.M_act!=N) throw std::runtime_error("not a total ring DTMC");
    std::vector<int> bits(N);
    for (int j=0; j<N; ++j)
        for (int i=0; i<n; ++i) bits[sys.init_ids[j]]|=m.init_states[j*n+i]<<i;
    for (int col=0; col<N; ++col) {
        std::vector<double> basis(N);
        basis[bits[col]]=1.;
        DeviceBuffer<double> v(basis),a(2*N),b(2*N);
        double *out=a.ptr,*in=b.ptr;
        for (int i=0;i<n;++i) {
            ring_factor<false><<<1,256>>>(n,i,i ? in : v.ptr,out);
            std::swap(in,out);
        }
        std::vector<double> values(2*N);
        CUDA_CHECK(cudaMemcpy(values.data(),in,2*N*sizeof(double),cudaMemcpyDeviceToHost));
        for (int i=0;i<N;++i) {
            int s=bits[i],wrap=s>>(n-1);
            double p=values[s+wrap*N],ref=0.;
            for (int k=sys.act_row_ptr[i];k<sys.act_row_ptr[i+1];++k)
                if (sys.col_idx[k]==col) {
                    if (sys.val_lo[k]!=sys.val_hi[k]) throw std::runtime_error("inexact oracle");
                    ref=sys.val_lo[k];
                }
            if (p!=ref || sys.is_goal[i]!=(std::popcount(unsigned(s^(((s<<1)|wrap)&(N-1))))==n-1))
                throw std::runtime_error("factored ring differs from explicit row or goal");
        }
    }
    std::puts("64/64 exact tensor entries and 8/8 stopping states match compiled CSR");
}

int defect_negative_control() {
    DeviceBuffer<int> rows(std::vector<int>{0,1,1}), cols(std::vector<int>{1});
    DeviceBuffer<double> rate(std::vector<double>{1.0}), initial(std::vector<double>{0.0,0.0}), mx(1);
    std::vector<double> c(16,0);
    auto defect=[&](){
        DeviceBuffer<double> coeff(c);
        gpu::polynomial_defect<<<1,kBlockSize>>>(2,rows.ptr,cols.ptr,rate.ptr,rate.ptr,1.,coeff.ptr,initial.ptr,mx.ptr);
        double error;
        CUDA_CHECK(cudaMemcpy(&error,mx.ptr,8,cudaMemcpyDeviceToHost));
        return error;
    };
    double clean=defect();
    c[3]=1;
    double corrupt=defect();
    std::printf("zero trajectory %g, corrupted interior coefficient %g, allowed 1e-6\n",clean,corrupt);
    std::fill(c.begin(),c.end(),1.0);
    double jump=defect();
    std::printf("corrupted initial knot: %g\n",jump);
    return !(clean==0 && corrupt>1e-6 && std::isinf(jump));
}

} // namespace

int main(int argc, char** argv) {
    try {
        qvbs::verify_hardware_directed_rounding();
        if (argc < 2) {
            std::fprintf(stderr, "Usage: qvbs_engine <model.qir> [--max-states N] [--max-iter N] [--tol F]\n");
            return 1;
        }
        if (std::string(argv[1]) == "--defect-control") return defect_negative_control();
        if (std::string(argv[1])=="--ring-check" && argc==3) {check_ring_rows(qvbs::load_qir(argv[2])); return 0;}
        if (std::string(argv[1])=="--ring-potential-control") {
            try {exact_ring_subset(3,std::vector<double>(8),0.,0);}
            catch (const std::runtime_error& e) {
                std::puts(e.what());
                return std::string(e.what())=="inexact three-token potential" ? 0 : 1;
            }
            return 1;
        }
        std::string qir_path = argv[1];
        int64_t max_states = 45000000;
        bool full_exploration = false;
        bool half_prefix=false;
        int prefix_cap = -1;
        int max_iter = 200000;
        double tol = 1e-6;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--prefix-cap" && i+1<argc) prefix_cap=std::stoi(argv[++i]);
            else if (a=="--half-prefix") half_prefix=true;
            else if (a == "--full-exploration") full_exploration = true;
            else if (a == "--max-states" && i + 1 < argc) max_states = std::stoll(argv[++i]);
            else if (a == "--max-iter" && i + 1 < argc) max_iter = std::stoi(argv[++i]);
            else if (a == "--tol" && i + 1 < argc) tol = std::stod(argv[++i]);
        }

        // Warm CUDA context so first benchmark doesn't pay cold init inside solve time
        CUDA_CHECK(cudaFree(nullptr));

        bool ring=qir_path=="--ring" && argc==3;
        SolveOutput out = ring ? solve_ring(std::stoi(argv[2])) :
            prefix_cap>=0 ? projection_pair(qvbs::load_qir(qir_path),prefix_cap,max_states,half_prefix) :
            solve_qir(qvbs::load_qir(qir_path), max_states, max_iter, tol, full_exploration);
        auto fmt_d = [](double x, int rounding = FE_TONEAREST) {
            if (std::isinf(x)) return std::string("null");
            RoundingGuard guard(rounding);
            char buf[320];
            // Preserve integer endpoints exactly. For fractional endpoints,
            // round the decimal rendering outward while retaining a binary64 round trip.
            std::snprintf(buf, sizeof(buf), std::trunc(x) == x ? "%.0f" : "%.18g", x);
            return std::string(buf);
        };
        std::string rational = out.rational_den ?
            "\"exact_ratio\": ["+std::to_string(out.rational_num)+","+std::to_string(out.rational_den)+"], " : "";
        std::printf(
            "{%s\"states\": %d, \"transitions\": %s, \"actions\": %d, "
            "\"L\": %s, \"U\": %s, \"gap\": %s, \"L_esc\": %.17g, \"U_esc\": %.17g, "
            "\"is_inf\": %s, \"certified\": %s, \"method\": \"%s\", "
            "\"t_explore_s\": %.6f, \"t_solve_s\": %.6f, \"t_total_s\": %.6f, \"mem_mb\": %.2f}\n",
            rational.c_str(), out.states, ring ? "null" : std::to_string(out.transitions).c_str(), out.actions,
            fmt_d(out.L, FE_DOWNWARD).c_str(), fmt_d(out.U, FE_UPWARD).c_str(), fmt_d(out.gap).c_str(),
            out.L_esc, out.U_esc,
            out.is_inf ? "true" : "false",
            out.certified ? "true" : "false",
            out.method.c_str(),
            out.t_explore_s, out.t_solve_s, out.t_total_s, out.mem_mb);
        return out.certified ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
