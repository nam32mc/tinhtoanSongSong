#include "kmeans.hpp"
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

std::string to_string(ttss::InitMethod init) {
    return (init == ttss::InitMethod::RANDOM) ? "random" : "kmeans++";
}

std::string to_string(ttss::KMeansMethod method) {
    return (method == ttss::KMeansMethod::SEQ) ? "seq" : "omp";
}

size_t count_mismatches(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t diff = (a.size() > b.size()) ? (a.size() - b.size()) : (b.size() - a.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++diff;
        }
    }
    return diff;
}

double compute_rel_diff(double actual, double ref) {
    return std::fabs(actual - ref) / std::max(std::fabs(ref), 1e-12);
}

ttss::KMeansResult execute_kmeans(const ttss::Dataset& ds, const ttss::KMeansConfig& cfg) {
    return (cfg.method == ttss::KMeansMethod::SEQ)
               ? ttss::kmeans_seq(ds, cfg)
               : ttss::kmeans_omp(ds, cfg);
}

struct BenchOut {
    double compute_median_ms = 0.0;
    std::vector<ttss::KMeansResult> run_results;
};

BenchOut run_case(const std::string& experiment,
                  const ttss::Dataset& ds,
                  double data_gen_ms,
                  const ttss::KMeansConfig& base_cfg,
                  const std::vector<uint64_t>& seeds_per_run,
                  const std::vector<ttss::KMeansResult>* seq_refs,
                  double seq_compute_median_ms,
                  int runs,
                  ttss::CsvWriter& runs_csv,
                  ttss::CsvWriter& summary_csv) {
    // 1 lan warm-up (khong tinh gio) de on dinh cache va xung nhip CPU
    {
        ttss::KMeansConfig warm_cfg = base_cfg;
        if (!seeds_per_run.empty()) {
            warm_cfg.seed = seeds_per_run.front();
        }
        ttss::do_not_optimize(execute_kmeans(ds, warm_cfg).inertia);
    }

    BenchOut out;
    out.run_results.reserve(static_cast<size_t>(runs));

    std::vector<double> init_s, assign_s, update_s, compute_s, total_s, iter_s, sse_s;
    size_t max_mismatches = 0;
    double max_rel_diff = 0.0;

    for (int r = 1; r <= runs; ++r) {
        ttss::KMeansConfig cfg = base_cfg;
        if (!seeds_per_run.empty()) {
            cfg.seed = seeds_per_run[static_cast<size_t>(r - 1)];
        }

        const ttss::KMeansResult res = execute_kmeans(ds, cfg);
        ttss::do_not_optimize(res.inertia);
        out.run_results.push_back(res);

        size_t mismatches = 0;
        double rel_diff = 0.0;
        if (seq_refs != nullptr && !seq_refs->empty()) {
            const size_t idx = (seq_refs->size() > 1) ? static_cast<size_t>(r - 1) : 0;
            mismatches = count_mismatches((*seq_refs)[idx].labels, res.labels);
            rel_diff = compute_rel_diff(res.inertia, (*seq_refs)[idx].inertia);
        }
        max_mismatches = std::max(max_mismatches, mismatches);
        max_rel_diff = std::max(max_rel_diff, rel_diff);

        const double total_ms = data_gen_ms + res.total_ms;
        init_s.push_back(res.init_centroids_ms);
        assign_s.push_back(res.assign_ms);
        update_s.push_back(res.update_ms);
        compute_s.push_back(res.compute_ms);
        total_s.push_back(total_ms);
        iter_s.push_back(static_cast<double>(res.iterations));
        sse_s.push_back(res.inertia);

        runs_csv.write_row({
            experiment, std::to_string(ds.n), std::to_string(ds.d),
            std::to_string(cfg.k), to_string(cfg.init), to_string(cfg.method),
            std::to_string(cfg.num_threads), std::to_string(r),
            ttss::fmt_double(data_gen_ms, 4), ttss::fmt_double(res.init_centroids_ms, 4),
            ttss::fmt_double(res.assign_ms, 4), ttss::fmt_double(res.update_ms, 4),
            ttss::fmt_double(res.compute_ms, 4), ttss::fmt_double(total_ms, 4),
            std::to_string(res.iterations), res.converged ? "1" : "0",
            ttss::fmt_double(res.inertia, 4), std::to_string(mismatches),
            ttss::fmt_double(rel_diff, 12)
        });
    }

    const auto init_st = ttss::compute_stats(init_s);
    const auto assign_st = ttss::compute_stats(assign_s);
    const auto update_st = ttss::compute_stats(update_s);
    const auto comp_st = ttss::compute_stats(compute_s);
    const auto tot_st = ttss::compute_stats(total_s);
    const auto iter_st = ttss::compute_stats(iter_s);
    const auto sse_st = ttss::compute_stats(sse_s);

    const double base_ms = (seq_compute_median_ms > 0.0) ? seq_compute_median_ms : comp_st.median;
    const double speedup = (comp_st.median > 0.0) ? (base_ms / comp_st.median) : 0.0;
    const double efficiency = (base_cfg.num_threads > 0)
                                  ? (speedup / static_cast<double>(base_cfg.num_threads))
                                  : 0.0;

    summary_csv.write_row({
        experiment, std::to_string(ds.n), std::to_string(ds.d),
        std::to_string(base_cfg.k), to_string(base_cfg.init), to_string(base_cfg.method),
        std::to_string(base_cfg.num_threads), std::to_string(runs),
        ttss::fmt_double(data_gen_ms, 4), ttss::fmt_double(init_st.median, 4),
        ttss::fmt_double(assign_st.median, 4), ttss::fmt_double(update_st.median, 4),
        ttss::fmt_double(comp_st.median, 4), ttss::fmt_double(comp_st.min_val, 4),
        ttss::fmt_double(comp_st.max_val, 4), ttss::fmt_double(comp_st.iqr, 4),
        ttss::fmt_double(comp_st.stddev, 4), ttss::fmt_double(tot_st.median, 4),
        ttss::fmt_double(speedup, 4), ttss::fmt_double(efficiency, 4),
        ttss::fmt_double(iter_st.median, 1), ttss::fmt_double(sse_st.median, 4),
        std::to_string(max_mismatches), ttss::fmt_double(max_rel_diff, 12)
    });

    out.compute_median_ms = comp_st.median;
    std::cout << "[" << experiment << "] N=" << ds.n << " D=" << ds.d << " K=" << base_cfg.k
              << " init=" << to_string(base_cfg.init) << " | " << to_string(base_cfg.method)
              << " T=" << base_cfg.num_threads
              << " | median=" << ttss::fmt_double(comp_st.median, 2) << " ms"
              << " | speedup=" << ttss::fmt_double(speedup, 2) << "x"
              << " | mismatch=" << max_mismatches << "\n";
    return out;
}

void run_seq_and_omp(const std::string& experiment,
                     const ttss::Dataset& ds,
                     double data_gen_ms,
                     int k,
                     int max_iters,
                     uint64_t seed,
                     ttss::InitMethod init,
                     const std::vector<int>& threads_list,
                     const std::vector<uint64_t>& seeds_per_run,
                     int runs,
                     ttss::CsvWriter& runs_csv,
                     ttss::CsvWriter& summary_csv) {
    ttss::KMeansConfig cfg;
    cfg.k = k;
    cfg.max_iters = max_iters;
    cfg.seed = seed;
    cfg.init = init;
    cfg.method = ttss::KMeansMethod::SEQ;
    cfg.num_threads = 1;

    const BenchOut seq_out = run_case(
        experiment, ds, data_gen_ms, cfg, seeds_per_run, nullptr, 0.0, runs, runs_csv, summary_csv);

    cfg.method = ttss::KMeansMethod::OMP;
    for (int t : threads_list) {
        cfg.num_threads = t;
        run_case(experiment, ds, data_gen_ms, cfg, seeds_per_run,
                 &seq_out.run_results, seq_out.compute_median_ms, runs, runs_csv, summary_csv);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool quick_mode = false;
        int runs = 5;
        int max_iters = 50;
        uint64_t seed = 42;
        std::string out_dir = "results";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--quick") {
                quick_mode = true;
            } else if (arg == "--runs" && i + 1 < argc) {
                runs = std::stoi(argv[++i]);
            } else if (arg == "--max-iters" && i + 1 < argc) {
                max_iters = std::stoi(argv[++i]);
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--outdir" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: kmeans [--quick] [--runs R] [--max-iters M] "
                             "[--seed S] [--outdir DIR]\n";
                return 0;
            }
        }

        if (quick_mode && runs == 5) {
            runs = 3;
        }
        if (runs < 1) {
            throw std::invalid_argument("--runs must be >= 1");
        }

        std::filesystem::create_directories(out_dir);
        ttss::CsvWriter runs_csv(out_dir + "/kmeans_runs.csv");
        ttss::CsvWriter summary_csv(out_dir + "/kmeans_summary.csv");

        runs_csv.write_row({
            "experiment", "n", "d", "k", "init_method", "method",
            "threads", "run_idx", "io_ms", "init_centroids_ms", "assign_ms",
            "update_ms", "compute_ms", "total_ms", "iterations", "converged",
            "inertia_sse", "mismatches_vs_seq", "inertia_rel_diff"
        });
        summary_csv.write_row({
            "experiment", "n", "d", "k", "init_method", "method",
            "threads", "runs", "io_ms", "init_centroids_median_ms", "assign_median_ms",
            "update_median_ms", "compute_median_ms", "compute_min_ms", "compute_max_ms",
            "compute_iqr_ms", "compute_std_ms", "total_median_ms", "speedup",
            "efficiency", "iterations", "inertia_sse", "mismatches_vs_seq",
            "inertia_rel_diff"
        });

        // 1. Scaling theo so diem N va so luong T
        const std::vector<size_t> scaling_n =
            quick_mode ? std::vector<size_t>{50000, 100000}
                       : std::vector<size_t>{100000, 500000, 2000000};
        const std::vector<int> scaling_threads =
            quick_mode ? std::vector<int>{1, 2, 4}
                       : std::vector<int>{1, 2, 4, 8, 12, 16, 24, 32};
        const size_t base_d = quick_mode ? 4 : 8;
        const int base_k = quick_mode ? 8 : 16;

        for (size_t n : scaling_n) {
            ttss::Timer t_gen;
            const ttss::Dataset ds = ttss::generate_gaussian_blobs(n, base_d, base_k, seed, 4.5, 12.0);
            run_seq_and_omp("scaling_n", ds, t_gen.elapsed_ms(), base_k, max_iters, seed,
                            ttss::InitMethod::KMEANS_PP, scaling_threads, {}, runs, runs_csv, summary_csv);
        }

        // 2. Khao sat so chieu D
        const std::vector<size_t> dims =
            quick_mode ? std::vector<size_t>{2, 8} : std::vector<size_t>{2, 8, 32};
        const size_t mid_n = quick_mode ? 50000 : 500000;
        const std::vector<int> mid_threads =
            quick_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 8, 16, 32};

        for (size_t d : dims) {
            ttss::Timer t_gen;
            const ttss::Dataset ds = ttss::generate_gaussian_blobs(mid_n, d, base_k, seed, 4.5, 12.0);
            run_seq_and_omp("dim_d", ds, t_gen.elapsed_ms(), base_k, max_iters, seed,
                            ttss::InitMethod::KMEANS_PP, mid_threads, {}, runs, runs_csv, summary_csv);
        }

        // 3. Khao sat so cum K
        const std::vector<int> ks =
            quick_mode ? std::vector<int>{4, 8} : std::vector<int>{8, 16, 64};

        for (int k : ks) {
            ttss::Timer t_gen;
            const ttss::Dataset ds = ttss::generate_gaussian_blobs(mid_n, base_d, k, seed, 4.5, 12.0);
            run_seq_and_omp("clusters_k", ds, t_gen.elapsed_ms(), k, max_iters, seed,
                            ttss::InitMethod::KMEANS_PP, mid_threads, {}, runs, runs_csv, summary_csv);
        }

        // 4. So sanh khoi tao Random vs K-Means++ qua nhieu seeds
        {
            std::vector<uint64_t> init_seeds = {42, 101, 202, 303, 404};
            while (init_seeds.size() < static_cast<size_t>(runs)) {
                init_seeds.push_back(500 + init_seeds.size() * 17);
            }
            init_seeds.resize(static_cast<size_t>(runs));

            ttss::Timer t_gen;
            const ttss::Dataset ds = ttss::generate_gaussian_blobs(mid_n, base_d, base_k, seed, 2.0, 30.0);
            const double gen_ms = t_gen.elapsed_ms();
            const std::vector<int> init_threads = {quick_mode ? 4 : 8};

            for (ttss::InitMethod init_m : {ttss::InitMethod::RANDOM, ttss::InitMethod::KMEANS_PP}) {
                run_seq_and_omp("init_quality", ds, gen_ms, base_k, max_iters, seed,
                                init_m, init_threads, init_seeds, runs, runs_csv, summary_csv);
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
