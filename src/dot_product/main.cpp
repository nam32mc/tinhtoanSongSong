#include "dot_product.hpp"
#include "../common/timer_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double compute_rel_err(double actual, double reference) {
    const double denom = std::max(std::fabs(reference), 1e-12);
    return std::fabs(actual - reference) / denom;
}

struct BenchOutput {
    double compute_median_ms = 0.0;
    double max_rel_err = 0.0;
};

BenchOutput run_benchmark_case(const std::string& experiment,
                               const std::vector<double>& a,
                               const std::vector<double>& b,
                               double init_ms,
                               double ref_result,
                               double seq_median_ms,
                               ttss::DotMethod method,
                               ttss::OmpSched sched,
                               int threads,
                               int runs,
                               int chunk,
                               ttss::CsvWriter& runs_csv,
                               ttss::CsvWriter& summary_csv) {
    // 1 lan warm-up (khong tinh gio) de on dinh cache va xung nhip CPU
    double warmup_val = (method == ttss::DotMethod::SEQ)
                            ? ttss::dot_product_seq(a, b)
                            : ttss::dot_product_omp(a, b, threads, method, sched, chunk);
    ttss::do_not_optimize(warmup_val);

    std::vector<double> compute_samples;
    std::vector<double> total_samples;
    compute_samples.reserve(static_cast<std::size_t>(runs));
    total_samples.reserve(static_cast<std::size_t>(runs));

    double max_rel_err = 0.0;
    for (int r = 1; r <= runs; ++r) {
        ttss::Timer timer;
        const double val = (method == ttss::DotMethod::SEQ)
                               ? ttss::dot_product_seq(a, b)
                               : ttss::dot_product_omp(a, b, threads, method, sched, chunk);
        const double compute_ms = timer.elapsed_ms();
        ttss::do_not_optimize(val);

        const double total_ms = init_ms + compute_ms;
        const double err = compute_rel_err(val, ref_result);
        max_rel_err = std::max(max_rel_err, err);

        compute_samples.push_back(compute_ms);
        total_samples.push_back(total_ms);

        runs_csv.write_row({
            experiment,
            std::to_string(a.size()),
            ttss::to_string(method),
            ttss::to_string(sched),
            std::to_string(threads),
            std::to_string(r),
            ttss::fmt_double(init_ms, 4),
            ttss::fmt_double(compute_ms, 4),
            ttss::fmt_double(total_ms, 4),
            ttss::fmt_double(val, 6),
            ttss::fmt_double(err, 12)
        });
    }

    const ttss::StatsSummary c_stats = ttss::compute_stats(compute_samples);
    const ttss::StatsSummary t_stats = ttss::compute_stats(total_samples);

    const double base_ms = (seq_median_ms > 0.0) ? seq_median_ms : c_stats.median;
    const double speedup = (c_stats.median > 0.0) ? (base_ms / c_stats.median) : 0.0;
    const double efficiency = (threads > 0) ? (speedup / static_cast<double>(threads)) : 0.0;

    summary_csv.write_row({
        experiment,
        std::to_string(a.size()),
        ttss::to_string(method),
        ttss::to_string(sched),
        std::to_string(threads),
        std::to_string(runs),
        ttss::fmt_double(init_ms, 4),
        ttss::fmt_double(c_stats.median, 4),
        ttss::fmt_double(c_stats.min_val, 4),
        ttss::fmt_double(c_stats.max_val, 4),
        ttss::fmt_double(c_stats.q1, 4),
        ttss::fmt_double(c_stats.q3, 4),
        ttss::fmt_double(c_stats.iqr, 4),
        ttss::fmt_double(c_stats.stddev, 4),
        ttss::fmt_double(t_stats.median, 4),
        ttss::fmt_double(speedup, 4),
        ttss::fmt_double(efficiency, 4),
        ttss::fmt_double(max_rel_err, 12)
    });

    std::cout << "[" << experiment << "] N=" << a.size()
              << " | " << ttss::to_string(method)
              << " (" << ttss::to_string(sched) << ")"
              << " | T=" << threads
              << " | median=" << ttss::fmt_double(c_stats.median, 3) << " ms"
              << " | speedup=" << ttss::fmt_double(speedup, 2) << "x"
              << " | err=" << ttss::fmt_double(max_rel_err, 10) << "\n";

    return {c_stats.median, max_rel_err};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool quick_mode = false;
        std::uint64_t seed = 42;
        int runs = 7;
        int chunk = 4096;
        std::string out_dir = "results";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--quick") {
                quick_mode = true;
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--runs" && i + 1 < argc) {
                runs = std::stoi(argv[++i]);
            } else if (arg == "--chunk" && i + 1 < argc) {
                chunk = std::stoi(argv[++i]);
            } else if (arg == "--outdir" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: dot_product [--quick] [--seed N] [--runs R] [--chunk C] [--outdir DIR]\n";
                return 0;
            }
        }

        if (quick_mode && runs == 7) {
            runs = 3;
        }

        std::filesystem::create_directories(out_dir);
        ttss::CsvWriter runs_csv(out_dir + "/dot_product_runs.csv");
        ttss::CsvWriter summary_csv(out_dir + "/dot_product_summary.csv");

        runs_csv.write_row({
            "experiment", "n", "method", "schedule", "threads", "run_idx",
            "init_ms", "compute_ms", "total_ms", "result", "rel_err"
        });
        summary_csv.write_row({
            "experiment", "n", "method", "schedule", "threads", "runs",
            "init_median_ms", "compute_median_ms", "compute_min_ms", "compute_max_ms",
            "compute_q1_ms", "compute_q3_ms", "compute_iqr_ms", "compute_std_ms",
            "total_median_ms", "speedup", "efficiency", "max_rel_err"
        });

        // ====================================================================
        // Thi nghiem 1: Scaling theo N va so luong (Threads)
        // ====================================================================
        const std::vector<std::size_t> scaling_sizes =
            quick_mode ? std::vector<std::size_t>{1000000, 5000000}
                       : std::vector<std::size_t>{1000000, 10000000, 50000000, 100000000};
        const std::vector<int> scaling_threads =
            quick_mode ? std::vector<int>{1, 2, 4, 8}
                       : std::vector<int>{1, 2, 4, 8, 12, 16, 24, 32};

        for (std::size_t n : scaling_sizes) {
            std::vector<double> a, b;
            ttss::Timer init_timer;
            ttss::generate_vectors(a, b, n, seed);
            const double init_ms = init_timer.elapsed_ms();
            const double ref_val = ttss::dot_product_seq(a, b);

            const BenchOutput seq_out = run_benchmark_case(
                "scaling", a, b, init_ms, ref_val, 0.0,
                ttss::DotMethod::SEQ, ttss::OmpSched::STATIC, 1,
                runs, chunk, runs_csv, summary_csv);

            for (int t : scaling_threads) {
                run_benchmark_case(
                    "scaling", a, b, init_ms, ref_val, seq_out.compute_median_ms,
                    ttss::DotMethod::OMP_REDUCTION, ttss::OmpSched::STATIC, t,
                    runs, chunk, runs_csv, summary_csv);
            }
        }

        // ====================================================================
        // Thi nghiem 2: So sanh phuong an dong bo & Schedule
        // ====================================================================
        const std::size_t cmp_n = quick_mode ? 2000000 : 50000000;
        const std::vector<int> cmp_threads =
            quick_mode ? std::vector<int>{1, 4}
                       : std::vector<int>{1, 4, 8, 16, 32};

        std::vector<double> a, b;
        ttss::Timer init_timer;
        ttss::generate_vectors(a, b, cmp_n, seed);
        const double init_ms = init_timer.elapsed_ms();
        const double ref_val = ttss::dot_product_seq(a, b);

        const BenchOutput seq_cmp = run_benchmark_case(
            "method_schedule", a, b, init_ms, ref_val, 0.0,
            ttss::DotMethod::SEQ, ttss::OmpSched::STATIC, 1,
            runs, chunk, runs_csv, summary_csv);

        // 2a. So sanh 3 phuong an dong bo (voi schedule static)
        const std::vector<ttss::DotMethod> methods = {
            ttss::DotMethod::OMP_REDUCTION,
            ttss::DotMethod::OMP_LOCAL_PADDED,
            ttss::DotMethod::OMP_ATOMIC
        };
        for (ttss::DotMethod m : methods) {
            for (int t : cmp_threads) {
                run_benchmark_case(
                    "method_schedule", a, b, init_ms, ref_val, seq_cmp.compute_median_ms,
                    m, ttss::OmpSched::STATIC, t,
                    runs, chunk, runs_csv, summary_csv);
            }
        }

        // 2b. So sanh schedule dynamic & guided (voi omp_reduction)
        const std::vector<ttss::OmpSched> extra_scheds = {
            ttss::OmpSched::DYNAMIC,
            ttss::OmpSched::GUIDED
        };
        for (ttss::OmpSched sc : extra_scheds) {
            for (int t : cmp_threads) {
                run_benchmark_case(
                    "method_schedule", a, b, init_ms, ref_val, seq_cmp.compute_median_ms,
                    ttss::DotMethod::OMP_REDUCTION, sc, t,
                    runs, chunk, runs_csv, summary_csv);
            }
        }

        runs_csv.flush();
        summary_csv.flush();
        std::cout << "Done! Saved CSV files to: " << out_dir << "/\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}