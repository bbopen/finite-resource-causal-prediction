#include "heat3d_common.hpp"

#include <omp.h>

namespace {

heat3d::VerificationResult run_cpu_case(const heat3d::BenchmarkSpec& spec, bool upper_only, double bb_tol) {
    using namespace heat3d;
    CSRMatrix mat = build_heat3d_csr(spec);
    const int N = mat.N;
    const int nnz = mat.nnz;
    const double h_step = mat.macro_h;
    const int nsteps = static_cast<int>(std::ceil(mat.T_final / h_step));
    const double lam = mat.mu * h_step;
    const int K = static_cast<int>(std::ceil(lam + 8.5 * std::sqrt(std::max(lam, 1.0)) + 30.0));
    const PoissonBounds pb_end = compute_poisson_bounds(lam, K);
    const int nthreads = omp_get_max_threads();

    const auto t0_total = std::chrono::steady_clock::now();

    StepHistory hist;
    hist.nsteps = nsteps;
    hist.K = K;
    hist.macro_h = h_step;
    hist.lam = lam;
    hist.M0 = mat.M0;
    hist.sks_hi.resize(static_cast<size_t>(nsteps) * (K + 1));
    if (!upper_only) hist.sks_lo.resize(static_cast<size_t>(nsteps) * (K + 1));
    hist.r_cum.resize(nsteps);
    hist.w_l1_hi.resize(nsteps);

    std::vector<double> w(N, 0.0), cur(N, 0.0), nxt(N, 0.0), acc(N, 0.0);
    std::vector<double> thr_dot(nthreads, 0.0), thr_l1(nthreads, 0.0);

    w[mat.xc] = 1.0;
    double r_cum = 0.0;
    const int* row_ptr = mat.row_ptr.data();
    const int* col_idx = mat.col_idx.data();
    const double* val_hi = mat.val_hi.data();
    const double* x0_hi = mat.x0_hi.data();

    for (int step = 0; step < nsteps; ++step) {
        const double pw0 = pb_end.hi[0];
        #pragma omp parallel
        {
            RoundingGuard g(FE_UPWARD);
            int tid = omp_get_thread_num();
            double d0 = 0.0, l1 = 0.0;
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < N; ++i) {
                double wi = w[i];
                cur[i] = wi;
                acc[i] = pw0 * wi;
                d0 += wi * x0_hi[i];
                l1 += wi;
            }
            thr_dot[tid] = d0;
            thr_l1[tid] = l1;
        }
        double s0_hi = 0.0, w_l1 = 0.0;
        {
            RoundingGuard g(FE_UPWARD);
            for (int t = 0; t < nthreads; ++t) {
                s0_hi = add_ru(s0_hi, thr_dot[t]);
                w_l1 = add_ru(w_l1, thr_l1[t]);
            }
        }
        hist.sks_hi[static_cast<size_t>(step) * (K + 1)] = s0_hi;
        hist.w_l1_hi[step] = w_l1;
        hist.r_cum[step] = r_cum;
        {
            RoundingGuard g(FE_UPWARD);
            r_cum = add_ru(r_cum, mul_ru(w_l1, pb_end.tail_hi));
        }

        for (int k = 1; k <= K; ++k) {
            const double pwk = pb_end.hi[k];
            const double* cur_p = cur.data();
            double* nxt_p = nxt.data();
            double* acc_p = acc.data();
            #pragma omp parallel
            {
                RoundingGuard g(FE_UPWARD);
                int tid = omp_get_thread_num();
                double d_loc = 0.0;
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < N; ++i) {
                    int beg = row_ptr[i];
                    int end = row_ptr[i + 1];
                    double sum = 0.0;
                    for (int p = beg; p < end; ++p) {
                        sum += val_hi[p] * cur_p[col_idx[p]];
                    }
                    nxt_p[i] = sum;
                    acc_p[i] += pwk * sum;
                    d_loc += sum * x0_hi[i];
                }
                thr_dot[tid] = d_loc;
            }
            double sk = 0.0;
            {
                RoundingGuard g(FE_UPWARD);
                for (int t = 0; t < nthreads; ++t) {
                    sk = add_ru(sk, thr_dot[t]);
                }
            }
            hist.sks_hi[static_cast<size_t>(step) * (K + 1) + k] = sk;
            cur.swap(nxt);
        }
        w.swap(acc);
    }
    const auto t_after_upper = std::chrono::steady_clock::now();

    if (!upper_only) {
        std::fill(w.begin(), w.end(), 0.0);
        w[mat.xc] = 1.0;
        const double* val_lo = mat.val_lo.data();
        const double* x0_lo = mat.x0_lo.data();
        for (int step = 0; step < nsteps; ++step) {
            const double pw0 = pb_end.lo[0];
            #pragma omp parallel
            {
                RoundingGuard g(FE_DOWNWARD);
                int tid = omp_get_thread_num();
                double d0 = 0.0;
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < N; ++i) {
                    double wi = w[i];
                    cur[i] = wi;
                    acc[i] = pw0 * wi;
                    d0 += wi * x0_lo[i];
                }
                thr_dot[tid] = d0;
            }
            double s0_lo = 0.0;
            {
                RoundingGuard g(FE_DOWNWARD);
                for (int t = 0; t < nthreads; ++t) {
                    s0_lo = add_rd(s0_lo, thr_dot[t]);
                }
            }
            hist.sks_lo[static_cast<size_t>(step) * (K + 1)] = s0_lo;
            for (int k = 1; k <= K; ++k) {
                const double pwk = pb_end.lo[k];
                const double* cur_p = cur.data();
                double* nxt_p = nxt.data();
                double* acc_p = acc.data();
                #pragma omp parallel
                {
                    RoundingGuard g(FE_DOWNWARD);
                    int tid = omp_get_thread_num();
                    double d_loc = 0.0;
                    #pragma omp for schedule(static) nowait
                    for (int i = 0; i < N; ++i) {
                        int beg = row_ptr[i];
                        int end = row_ptr[i + 1];
                        double sum = 0.0;
                        for (int p = beg; p < end; ++p) {
                            sum += val_lo[p] * cur_p[col_idx[p]];
                        }
                        nxt_p[i] = sum;
                        acc_p[i] += pwk * sum;
                        d_loc += sum * x0_lo[i];
                    }
                    thr_dot[tid] = d_loc;
                }
                double sk = 0.0;
                {
                    RoundingGuard g(FE_DOWNWARD);
                    for (int t = 0; t < nthreads; ++t) {
                        sk = add_rd(sk, thr_dot[t]);
                    }
                }
                hist.sks_lo[static_cast<size_t>(step) * (K + 1) + k] = sk;
                cur.swap(nxt);
            }
            w.swap(acc);
        }
    }
    const auto t_after_prop = std::chrono::steady_clock::now();

    VerificationResult res;
    res.name = spec.name;
    res.N = N;
    res.nnz = nnz;
    res.mu = mat.mu;
    res.macro_h = h_step;
    res.nsteps = nsteps;
    res.K = K;
    res.tail_step_hi = pb_end.tail_hi;
    size_t upper_bytes = static_cast<size_t>(N + 1) * sizeof(int) + static_cast<size_t>(nnz) * sizeof(int) +
                         static_cast<size_t>(nnz) * sizeof(double) + static_cast<size_t>(5ULL * N) * sizeof(double);
    size_t total_bytes = upper_bytes + (upper_only ? 0ULL : static_cast<size_t>(nnz + N) * sizeof(double));
    res.mem_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    const auto t_bnb0 = std::chrono::steady_clock::now();
    verify_continuous_bnb(hist, pb_end, bb_tol, !upper_only, res);
    const auto t_bnb1 = std::chrono::steady_clock::now();

    double bnb_s = std::chrono::duration<double>(t_bnb1 - t_bnb0).count();
    res.elapsed_upper_s = std::chrono::duration<double>(t_after_upper - t0_total).count() + bnb_s;
    res.elapsed_total_s = std::chrono::duration<double>(t_after_prop - t0_total).count() + bnb_s;
    res.pass_sound = !upper_only ? (res.L_max <= res.U_max) : (res.U_max > 0.0);
    if (spec.ref_Tmax > 0.0) {
        res.pass_spec = upper_only
            ? (res.U_max >= spec.ref_Tmax && res.U_max <= spec.ref_Tmax + mat.spec_delta)
            : (res.U_max >= spec.ref_Tmax && res.U_max <= spec.ref_Tmax + mat.spec_delta && res.L_max >= spec.ref_Tmax - 1e-6);
    } else {
        res.pass_spec = res.pass_sound;
    }
    return res;
}

} // namespace

int main(int argc, char** argv) {
    try {
        heat3d::verify_hardware_directed_rounding();
        std::string target = "HEAT04";
        bool upper_only = false;
        double bb_tol = 1e-6;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--case" && i + 1 < argc) target = argv[++i];
            else if (arg == "--upper-only") upper_only = true;
            else if (arg == "--bb-tol" && i + 1 < argc) bb_tol = std::stod(argv[++i]);
        }
        auto specs = heat3d::all_benchmark_specs();
        std::printf("CPU OpenMP threads: %d\n", omp_get_max_threads());
        std::printf("%-9s | %9s | %5s | %4s | %10s | %10s | %9s | %8s | %8s | %7s | %s\n",
                    "Case", "N", "Steps", "K", "L_max", "U_max", "Gap", "t_up(s)", "t_tot(s)", "Mem(MB)", "Verdict");
        std::printf("-----------------------------------------------------------------------------------------------------------------------\n");
        for (const auto& s : specs) {
            if (target != "ALL" && target != s.name) continue;
            auto res = run_cpu_case(s, upper_only, bb_tol);
            std::printf("%-9s | %9d | %5d | %4d | %.8f | %.8f | %.2e | %8.3f | %8.3f | %7.1f | %s\n",
                        res.name.c_str(), res.N, res.nsteps, res.K,
                        res.L_max, res.U_max, res.gap,
                        res.elapsed_upper_s, res.elapsed_total_s, res.mem_mb,
                        (res.pass_spec && res.pass_sound) ? "PASS" : "FAIL");
            std::fflush(stdout);
            if (!(res.pass_spec && res.pass_sound)) return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
