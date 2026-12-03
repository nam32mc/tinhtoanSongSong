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
    switch (init) {
        case ttss::InitMethod::RANDOM:    return "random";
        case ttss::InitMethod::KMEANS_PP: return "kmeans++";
    }
    return "unknown";
}

std::string to_string(ttss::KMeansMethod method) {
    switch (method) {
        case ttss::KMeansMethod::SEQ:           return "seq";
        case ttss::KMeansMethod::OMP_LOCAL_DET: return "omp_local_det";
        case ttss::KMeansMethod::OMP_CRITICAL:  return "omp_critical";
        case ttss::KMeansMethod::OMP_ATOMIC:    return "omp_atomic";
    }
    return "unknown";
}

std::string to_string(ttss::OmpSched sched) {
    switch (sched) {
        case ttss::OmpSched::STATIC:  return "static";
        case ttss::OmpSched::DYNAMIC: return "dynamic";
        case ttss::OmpSched::GUIDED:  return "guided";
    }
    return "unknown";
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
    const double denom = std::max(std::fabs(ref), 1e-12);
    return std::fabs(actual - ref) / denom;
}

ttss::KMeansResult execute_kmeans(const ttss::Dataset& ds, const ttss::KMeansConfig& cfg) {
    return (cfg.method == ttss::KMeansMethod::SEQ)
               ? ttss::kmeans_seq(ds, cfg)
               : ttss::kmeans_omp(ds, cfg);
}

struct BenchSummaryOut {
    double compute_median_ms = 0.0;
    std::vector<ttss::KMeansResult> run_results;
};

BenchSummaryOut run_kmeans_case(const std::string& experiment,
                                const ttss::Dataset& ds,
                                double io_ms,
                                const ttss::KMeansConfig& base_cfg,
                                const std::vector<uint64_t>& seeds_per_run,
                                const std::vector<ttss::KMeansResult>* seq_refs,
                                double seq_compute_median_ms,
                                int runs,
                                ttss::CsvWriter& runs_csv,
                                ttss::CsvWriter& summary_csv) {
    // 1 lan warm-up (khong tinh gio) de lam nong cache va on dinh xung nhip CPU
    {
        ttss::KMeansConfig warm_cfg = base_cfg;
        if (!seeds_per_run.empty()) {
            warm_cfg.seed = seeds_per_run.front();
        }
        ttss::KMeansResult warm_res = execute_kmeans(ds, warm_cfg);
        ttss::do_not_optimize(warm_res.inertia);
    }

    BenchSummaryOut out;
    out.run_results.reserve(static_cast<size_t>(runs));

    std::vector<double> init_samples;
    std::vector<double> assign_samples;
    std::vector<double> update_samples;
    std::vector<double> compute_samples;
    std::vector<double> total_samples;
    std::vector<double> iter_samples;
    std::vector<double> inertia_samples;

    size_t max_mismatches = 0;
    double max_inertia_rel_diff = 0.0;

    for (int r = 1; r <= runs; ++r) {
        ttss::KMeansConfig run_cfg = base_cfg;
        if (!seeds_per_run.empty()) {
            run_cfg.seed = seeds_per_run[static_cast<size_t>(r - 1)];
        }

        const ttss::KMeansResult res = execute_kmeans(ds, run_cfg);
        ttss::do_not_optimize(res.inertia);
        out.run_results.push_back(res);

        size_t mismatches = 0;
        double inertia_rel_diff = 0.0;
        if (seq_refs != nullptr && !seq_refs->empty()) {
            const size_t ref_idx = (seq_refs->size() > 1) ? static_cast<size_t>(r - 1) : 0;
            const ttss::KMeansResult& ref = (*seq_refs)[ref_idx];
            mismatches = count_mismatches(ref.labels, res.labels);
            inertia_rel_diff = compute_rel_diff(res.inertia, ref.inertia);
        }

        max_mismatches = std::max(max_mismatches, mismatches);
        max_inertia_rel_diff = std::max(max_inertia_rel_diff, inertia_rel_diff);

        const double total_with_io_ms = io_ms + res.total_ms;

        init_samples.push_back(res.init_centroids_ms);
        assign_samples.push_back(res.assign_ms);
        update_samples.push_back(res.update_ms);
        compute_samples.push_back(res.compute_ms);
        total_samples.push_back(total_with_io_ms);
        iter_samples.push_back(static_cast<double>(res.iterations));
        inertia_samples.push_back(res.inertia);

        runs_csv.write_row({
            experiment,
            std::to_string(ds.n),
            std::to_string(ds.d),
            std::to_string(run_cfg.k),
            to_string(run_cfg.init),
            to_string(run_cfg.method),
            to_string(run_cfg.sched),
            std::to_string(run_cfg.num_threads),
            std::to_string(r),
            ttss::fmt_double(io_ms, 4),
            ttss::fmt_double(res.init_centroids_ms, 4),
            ttss::fmt_double(res.assign_ms, 4),
            ttss::fmt_double(res.update_ms, 4),
            ttss::fmt_double(res.compute_ms, 4),
            ttss::fmt_double(total_with_io_ms, 4),
            std::to_string(res.iterations),
            res.converged ? "1" : "0",
            ttss::fmt_double(res.inertia, 4),
            std::to_string(mismatches),
            ttss::fmt_double(inertia_rel_diff, 12)
        });
    }

    const ttss::StatsSummary init_st = ttss::compute_stats(init_samples);
    const ttss::StatsSummary assign_st = ttss::compute_stats(assign_samples);
    const ttss::StatsSummary update_st = ttss::compute_stats(update_samples);
    const ttss::StatsSummary comp_st = ttss::compute_stats(compute_samples);
    const ttss::StatsSummary tot_st = ttss::compute_stats(total_samples);
    const ttss::StatsSummary iter_st = ttss::compute_stats(iter_samples);
    const ttss::StatsSummary sse_st = ttss::compute_stats(inertia_samples);

    const double base_ms = (seq_compute_median_ms > 0.0) ? seq_compute_median_ms : comp_st.median;
    const double speedup = (comp_st.median > 0.0) ? (base_ms / comp_st.median) : 0.0;
    const double efficiency =
        (base_cfg.num_threads > 0) ? (speedup / static_cast<double>(base_cfg.num_threads)) : 0.0;

    summary_csv.write_row({
        experiment,
        std::to_string(ds.n),
        std::to_string(ds.d),
        std::to_string(base_cfg.k),
        to_string(base_cfg.init),
        to_string(base_cfg.method),
        to_string(base_cfg.sched),
        std::to_string(base_cfg.num_threads),
        std::to_string(runs),
        ttss::fmt_double(io_ms, 4),
        ttss::fmt_double(init_st.median, 4),
        ttss::fmt_double(assign_st.median, 4),
        ttss::fmt_double(update_st.median, 4),
        ttss::fmt_double(comp_st.median, 4),
        ttss::fmt_double(comp_st.min_val, 4),
        ttss::fmt_double(comp_st.max_val, 4),
        ttss::fmt_double(comp_st.iqr, 4),
        ttss::fmt_double(comp_st.stddev, 4),
        ttss::fmt_double(tot_st.median, 4),
        ttss::fmt_double(speedup, 4),
        ttss::fmt_double(efficiency, 4),
        ttss::fmt_double(iter_st.median, 1),
        ttss::fmt_double(sse_st.median, 4),
        std::to_string(max_mismatches),
        ttss::fmt_double(max_inertia_rel_diff, 12)
    });

    out.compute_median_ms = comp_st.median;

    std::cout << "[" << experiment << "] N=" << ds.n
              << " D=" << ds.d
              << " K=" << base_cfg.k
              << " init=" << to_string(base_cfg.init)
              << " | " << to_string(base_cfg.method)
              << " (" << to_string(base_cfg.sched) << ")"
              << " | T=" << base_cfg.num_threads
              << " | median=" << ttss::fmt_double(comp_st.median, 2) << " ms"
              << " | speedup=" << ttss::fmt_double(speedup, 2) << "x"
              << " | iter=" << ttss::fmt_double(iter_st.median, 1)
              << " | mismatch=" << max_mismatches << "\n";

    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool quick_mode = false;
        int runs = 5;
        int max_iters = 50;
        int chunk = 1024;
        uint64_t seed = 42;
        std::string out_dir = "results";
        std::string input_csv;
        int input_k = 3;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--quick") {
                quick_mode = true;
            } else if (arg == "--runs" && i + 1 < argc) {
                runs = std::stoi(argv[++i]);
            } else if (arg == "--max-iters" && i + 1 < argc) {
                max_iters = std::stoi(argv[++i]);
            } else if (arg == "--chunk" && i + 1 < argc) {
                chunk = std::stoi(argv[++i]);
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else if (arg == "--outdir" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (arg == "--input" && i + 1 < argc) {
                input_csv = argv[++i];
            } else if (arg == "--k" && i + 1 < argc) {
                input_k = std::stoi(argv[++i]);
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: kmeans [--quick] [--runs R] [--max-iters M] [--chunk C] "
                             "[--seed S] [--outdir DIR] [--input CSV --k K]\n";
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

        // Che do chay tren 1 file CSV tuy chon (do rieng io_ms)
        if (!input_csv.empty()) {
            double io_ms = 0.0;
            const ttss::Dataset ds = ttss::load_dataset_csv(input_csv, &io_ms);

            ttss::CsvWriter runs_csv(out_dir + "/kmeans_csv_runs.csv");
            ttss::CsvWriter summary_csv(out_dir + "/kmeans_csv_summary.csv");
            const std::vector<std::string> runs_hdr = {
                "experiment", "n", "d", "k", "init_method", "method", "schedule",
                "threads", "run_idx", "io_ms", "init_centroids_ms", "assign_ms",
                "update_ms", "compute_ms", "total_ms", "iterations", "converged",
                "inertia_sse", "mismatches_vs_seq", "inertia_rel_diff"
            };
            const std::vector<std::string> sum_hdr = {
                "experiment", "n", "d", "k", "init_method", "method", "schedule",
                "threads", "runs", "io_ms", "init_centroids_median_ms", "assign_median_ms",
                "update_median_ms", "compute_median_ms", "compute_min_ms", "compute_max_ms",
                "compute_iqr_ms", "compute_std_ms", "total_median_ms", "speedup",
                "efficiency", "iterations", "inertia_sse", "mismatches_vs_seq",
                "inertia_rel_diff"
            };
            runs_csv.write_row(runs_hdr);
            summary_csv.write_row(sum_hdr);

            ttss::KMeansConfig cfg;
            cfg.k = input_k;
            cfg.max_iters = max_iters;
            cfg.seed = seed;
            cfg.chunk = chunk;
            cfg.init = ttss::InitMethod::KMEANS_PP;
            cfg.method = ttss::KMeansMethod::SEQ;
            cfg.num_threads = 1;

            const BenchSummaryOut seq_out = run_kmeans_case(
                "csv_input", ds, io_ms, cfg, {}, nullptr, 0.0, runs, runs_csv, summary_csv);

            const std::vector<int> csv_threads =
                quick_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8, 16};
            cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
            for (int t : csv_threads) {
                cfg.num_threads = t;
                run_kmeans_case("csv_input", ds, io_ms, cfg, {}, &seq_out.run_results,
                                seq_out.compute_median_ms, runs, runs_csv, summary_csv);
            }
            runs_csv.flush();
            summary_csv.flush();
            std::cout << "Done CSV benchmark! io_ms=" << ttss::fmt_double(io_ms, 3) << " ms\n";
            return 0;
        }

        ttss::CsvWriter runs_csv(out_dir + "/kmeans_runs.csv");
        ttss::CsvWriter summary_csv(out_dir + "/kmeans_summary.csv");

        runs_csv.write_row({
            "experiment", "n", "d", "k", "init_method", "method", "schedule",
            "threads", "run_idx", "io_ms", "init_centroids_ms", "assign_ms",
            "update_ms", "compute_ms", "total_ms", "iterations", "converged",
            "inertia_sse", "mismatches_vs_seq", "inertia_rel_diff"
        });
        summary_csv.write_row({
            "experiment", "n", "d", "k", "init_method", "method", "schedule",
            "threads", "runs", "io_ms", "init_centroids_median_ms", "assign_median_ms",
            "update_median_ms", "compute_median_ms", "compute_min_ms", "compute_max_ms",
            "compute_iqr_ms", "compute_std_ms", "total_median_ms", "speedup",
            "efficiency", "iterations", "inertia_sse", "mismatches_vs_seq",
            "inertia_rel_diff"
        });

        // ====================================================================
        // Thi nghiem 1: Scaling theo so diem N & so luong (Threads)
        // ====================================================================
        const std::vector<size_t> scaling_n =
            quick_mode ? std::vector<size_t>{50000, 100000}
                       : std::vector<size_t>{100000, 500000, 2000000};
        const size_t scaling_d = quick_mode ? 4 : 8;
        const int scaling_k = quick_mode ? 8 : 16;
        const std::vector<int> scaling_threads =
            quick_mode ? std::vector<int>{1, 2, 4}
                       : std::vector<int>{1, 2, 4, 8, 12, 16};

        for (size_t n : scaling_n) {
            ttss::Timer data_timer;
            const ttss::Dataset ds =
                ttss::generate_gaussian_blobs(n, scaling_d, scaling_k, seed, 4.5, 12.0);
            const double data_gen_ms = data_timer.elapsed_ms();

            ttss::KMeansConfig cfg;
            cfg.k = scaling_k;
            cfg.max_iters = max_iters;
            cfg.seed = seed;
            cfg.chunk = chunk;
            cfg.init = ttss::InitMethod::KMEANS_PP;
            cfg.method = ttss::KMeansMethod::SEQ;
            cfg.num_threads = 1;

            const BenchSummaryOut seq_out = run_kmeans_case(
                "scaling_n", ds, data_gen_ms, cfg, {}, nullptr, 0.0, runs, runs_csv, summary_csv);

            cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
            for (int t : scaling_threads) {
                cfg.num_threads = t;
                run_kmeans_case("scaling_n", ds, data_gen_ms, cfg, {}, &seq_out.run_results,
                                seq_out.compute_median_ms, runs, runs_csv, summary_csv);
            }
        }

        // ====================================================================
        // Thi nghiem 2: So sanh 3 phuong an xu ly tranh chap & Schedule
        // ====================================================================
        const size_t cmp_n = quick_mode ? 100000 : 500000;
        const size_t cmp_d = quick_mode ? 4 : 8;
        const int cmp_k = quick_mode ? 8 : 16;
        const std::vector<int> cmp_threads =
            quick_mode ? std::vector<int>{1, 4}
                       : std::vector<int>{1, 4, 8, 12, 16};

        {
            ttss::Timer data_timer;
            const ttss::Dataset ds =
                ttss::generate_gaussian_blobs(cmp_n, cmp_d, cmp_k, seed, 4.5, 12.0);
            const double data_gen_ms = data_timer.elapsed_ms();

            ttss::KMeansConfig cfg;
            cfg.k = cmp_k;
            cfg.max_iters = max_iters;
            cfg.seed = seed;
            cfg.chunk = chunk;
            cfg.init = ttss::InitMethod::KMEANS_PP;
            cfg.method = ttss::KMeansMethod::SEQ;
            cfg.num_threads = 1;

            const BenchSummaryOut seq_out = run_kmeans_case(
                "method_schedule", ds, data_gen_ms, cfg, {}, nullptr, 0.0, runs, runs_csv, summary_csv);

            // 2a. 3 phuong an xu ly tranh chap (static schedule)
            for (ttss::KMeansMethod m : {ttss::KMeansMethod::OMP_LOCAL_DET,
                                         ttss::KMeansMethod::OMP_CRITICAL,
                                         ttss::KMeansMethod::OMP_ATOMIC}) {
                cfg.method = m;
                cfg.sched = ttss::OmpSched::STATIC;
                for (int t : cmp_threads) {
                    cfg.num_threads = t;
                    run_kmeans_case("method_schedule", ds, data_gen_ms, cfg, {},
                                    &seq_out.run_results, seq_out.compute_median_ms,
                                    runs, runs_csv, summary_csv);
                }
            }

            // 2b. So sanh schedule dynamic & guided (voi omp_local_det)
            cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
            for (ttss::OmpSched sc : {ttss::OmpSched::DYNAMIC, ttss::OmpSched::GUIDED}) {
                cfg.sched = sc;
                for (int t : cmp_threads) {
                    cfg.num_threads = t;
                    run_kmeans_case("method_schedule", ds, data_gen_ms, cfg, {},
                                    &seq_out.run_results, seq_out.compute_median_ms,
                                    runs, runs_csv, summary_csv);
                }
            }
        }

        // ====================================================================
        // Thi nghiem 3: Khao sat so chieu D
        // ====================================================================
        const std::vector<size_t> dims =
            quick_mode ? std::vector<size_t>{2, 8} : std::vector<size_t>{2, 8, 32};
        const size_t dim_n = quick_mode ? 50000 : 500000;
        const int dim_k = quick_mode ? 8 : 16;
        const std::vector<int> dim_threads =
            quick_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 8, 16};

        for (size_t d : dims) {
            ttss::Timer data_timer;
            const ttss::Dataset ds =
                ttss::generate_gaussian_blobs(dim_n, d, dim_k, seed, 4.5, 12.0);
            const double data_gen_ms = data_timer.elapsed_ms();

            ttss::KMeansConfig cfg;
            cfg.k = dim_k;
            cfg.max_iters = max_iters;
            cfg.seed = seed;
            cfg.chunk = chunk;
            cfg.init = ttss::InitMethod::KMEANS_PP;
            cfg.method = ttss::KMeansMethod::SEQ;
            cfg.num_threads = 1;

            const BenchSummaryOut seq_out = run_kmeans_case(
                "dim_d", ds, data_gen_ms, cfg, {}, nullptr, 0.0, runs, runs_csv, summary_csv);

            cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
            for (int t : dim_threads) {
                cfg.num_threads = t;
                run_kmeans_case("dim_d", ds, data_gen_ms, cfg, {}, &seq_out.run_results,
                                seq_out.compute_median_ms, runs, runs_csv, summary_csv);
            }
        }

        // ====================================================================
        // Thi nghiem 4: Khao sat so cum K
        // ====================================================================
        const std::vector<int> ks =
            quick_mode ? std::vector<int>{4, 8} : std::vector<int>{8, 16, 64};
        const size_t k_n = quick_mode ? 50000 : 500000;
        const size_t k_d = quick_mode ? 4 : 8;
        const std::vector<int> k_threads =
            quick_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 8, 16};

        for (int k : ks) {
            ttss::Timer data_timer;
            const ttss::Dataset ds =
                ttss::generate_gaussian_blobs(k_n, k_d, k, seed, 4.5, 12.0);
            const double data_gen_ms = data_timer.elapsed_ms();

            ttss::KMeansConfig cfg;
            cfg.k = k;
            cfg.max_iters = max_iters;
            cfg.seed = seed;
            cfg.chunk = chunk;
            cfg.init = ttss::InitMethod::KMEANS_PP;
            cfg.method = ttss::KMeansMethod::SEQ;
            cfg.num_threads = 1;

            const BenchSummaryOut seq_out = run_kmeans_case(
                "clusters_k", ds, data_gen_ms, cfg, {}, nullptr, 0.0, runs, runs_csv, summary_csv);

            cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
            for (int t : k_threads) {
                cfg.num_threads = t;
                run_kmeans_case("clusters_k", ds, data_gen_ms, cfg, {}, &seq_out.run_results,
                                seq_out.compute_median_ms, runs, runs_csv, summary_csv);
            }
        }

        // ====================================================================
        // Thi nghiem 5: Khao sat cach khoi tao (Random vs K-Means++) & Hoi tu
        // ====================================================================
        {
            const size_t init_n = quick_mode ? 50000 : 500000;
            const size_t init_d = quick_mode ? 4 : 8;
            const int init_k = quick_mode ? 8 : 16;
            const int par_threads = quick_mode ? 4 : 8;

            std::vector<uint64_t> init_seeds = {42, 101, 202, 303, 404};
            if (static_cast<size_t>(runs) > init_seeds.size()) {
                for (size_t idx = init_seeds.size(); idx < static_cast<size_t>(runs); ++idx) {
                    init_seeds.push_back(500 + idx * 17);
                }
            } else {
                init_seeds.resize(static_cast<size_t>(runs));
            }

            ttss::Timer data_timer;
            // cluster_std = 2.0, center_box = 30.0 de the hien ro chenh lech khoi tao
            const ttss::Dataset ds =
                ttss::generate_gaussian_blobs(init_n, init_d, init_k, seed, 2.0, 30.0);
            const double data_gen_ms = data_timer.elapsed_ms();

            for (ttss::InitMethod init_m : {ttss::InitMethod::RANDOM, ttss::InitMethod::KMEANS_PP}) {
                ttss::KMeansConfig cfg;
                cfg.k = init_k;
                cfg.max_iters = max_iters;
                cfg.seed = seed;
                cfg.chunk = chunk;
                cfg.init = init_m;
                cfg.method = ttss::KMeansMethod::SEQ;
                cfg.num_threads = 1;

                const BenchSummaryOut seq_out = run_kmeans_case(
                    "init_quality", ds, data_gen_ms, cfg, init_seeds, nullptr, 0.0,
                    runs, runs_csv, summary_csv);

                cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
                cfg.num_threads = par_threads;
                run_kmeans_case("init_quality", ds, data_gen_ms, cfg, init_seeds,
                                &seq_out.run_results, seq_out.compute_median_ms,
                                runs, runs_csv, summary_csv);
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
