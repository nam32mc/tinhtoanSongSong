#include "../src/kmeans/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void check_true(const std::string& name, bool cond, const std::string& detail = "") {
    if (!cond) {
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) {
            std::cerr << " | " << detail;
        }
        std::cerr << "\n";
        ++g_failed;
    } else {
        std::cout << "[PASS] " << name << "\n";
    }
}

void expect_near(const std::string& name, double actual, double expected, double tol = 1e-9) {
    const double denom = std::max(std::fabs(expected), 1e-12);
    const double rel_err = std::fabs(actual - expected) / denom;
    const double abs_err = std::fabs(actual - expected);
    const bool ok = (std::fabs(expected) < 1e-12) ? (abs_err <= tol) : (rel_err <= tol);
    if (!ok) {
        std::cerr << "[FAIL] " << name
                  << " | expected=" << expected
                  << ", actual=" << actual
                  << ", rel_err=" << rel_err << "\n";
        ++g_failed;
    } else {
        std::cout << "[PASS] " << name << "\n";
    }
}

size_t count_mismatches(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            ++diff;
        }
    }
    return diff;
}

bool centroids_match_unordered(const std::vector<double>& actual,
                               const std::vector<std::vector<double>>& expected_centers,
                               size_t d,
                               double tol = 1e-9) {
    const size_t k = expected_centers.size();
    if (actual.size() != k * d) {
        return false;
    }
    std::vector<bool> used(k, false);
    for (const auto& exp_c : expected_centers) {
        bool found = false;
        for (size_t c = 0; c < k; ++c) {
            if (used[c]) {
                continue;
            }
            double max_diff = 0.0;
            for (size_t j = 0; j < d; ++j) {
                max_diff = std::max(max_diff, std::fabs(actual[c * d + j] - exp_c[j]));
            }
            if (max_diff <= tol) {
                used[c] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

void test_sample_csv_analytical() {
    double io_ms = -1.0;
    const ttss::Dataset ds = ttss::load_dataset_csv("data/sample_kmeans_2d.csv", &io_ms);
    check_true("sample_csv_loaded", ds.n == 12 && ds.d == 2 && io_ms >= 0.0,
               "n=" + std::to_string(ds.n) + ", d=" + std::to_string(ds.d));

    const std::vector<std::vector<double>> expected_centers = {
        {0.0, 0.0},
        {10.0, 0.0},
        {0.0, 10.0}
    };
    const double expected_sse = 12.0;

    ttss::KMeansConfig seq_cfg;
    seq_cfg.k = 3;
    seq_cfg.max_iters = 50;
    seq_cfg.tol = 1e-9;
    seq_cfg.seed = 42;
    seq_cfg.init = ttss::InitMethod::KMEANS_PP;
    seq_cfg.method = ttss::KMeansMethod::SEQ;

    const ttss::KMeansResult seq_res = ttss::kmeans_seq(ds, seq_cfg);
    check_true("sample_csv_seq_converged", seq_res.converged);
    expect_near("sample_csv_seq_sse", seq_res.inertia, expected_sse);
    check_true("sample_csv_seq_centroids",
               centroids_match_unordered(seq_res.centroids, expected_centers, 2));

    for (ttss::KMeansMethod m : {ttss::KMeansMethod::OMP_LOCAL_DET,
                                 ttss::KMeansMethod::OMP_CRITICAL,
                                 ttss::KMeansMethod::OMP_ATOMIC}) {
        for (int t : {1, 4, 8}) {
            ttss::KMeansConfig par_cfg = seq_cfg;
            par_cfg.method = m;
            par_cfg.num_threads = t;
            const ttss::KMeansResult par_res = ttss::kmeans_omp(ds, par_cfg);
            const std::string tag = "sample_csv_m" + std::to_string(static_cast<int>(m)) +
                                    "_t" + std::to_string(t);
            expect_near(tag + "_sse", par_res.inertia, expected_sse);
            check_true(tag + "_centroids",
                       centroids_match_unordered(par_res.centroids, expected_centers, 2));
            if (m == ttss::KMeansMethod::OMP_LOCAL_DET) {
                check_true(tag + "_0_mismatches",
                           count_mismatches(seq_res.labels, par_res.labels) == 0);
            }
        }
    }
}

void test_monotonic_inertia() {
    const ttss::Dataset ds = ttss::generate_gaussian_blobs(3000, 4, 6, 77, 2.5, 10.0);

    ttss::KMeansConfig cfg;
    cfg.k = 6;
    cfg.tol = 1e-12;
    cfg.seed = 123;
    cfg.init = ttss::InitMethod::RANDOM;

    double prev_seq_inertia = std::numeric_limits<double>::max();
    double prev_omp_inertia = std::numeric_limits<double>::max();
    bool seq_mono = true;
    bool omp_mono = true;
    bool exact_match = true;

    for (int max_it = 1; max_it <= 6; ++max_it) {
        cfg.max_iters = max_it;
        cfg.method = ttss::KMeansMethod::SEQ;
        cfg.num_threads = 1;
        const ttss::KMeansResult seq_r = ttss::kmeans_seq(ds, cfg);

        cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
        cfg.num_threads = 4;
        const ttss::KMeansResult omp_r = ttss::kmeans_omp(ds, cfg);

        if (seq_r.inertia > prev_seq_inertia + 1e-9) {
            seq_mono = false;
        }
        if (omp_r.inertia > prev_omp_inertia + 1e-9) {
            omp_mono = false;
        }
        if (count_mismatches(seq_r.labels, omp_r.labels) != 0) {
            exact_match = false;
        }
        prev_seq_inertia = seq_r.inertia;
        prev_omp_inertia = omp_r.inertia;
    }

    check_true("monotonic_inertia_seq", seq_mono);
    check_true("monotonic_inertia_omp_local_det", omp_mono);
    check_true("monotonic_steps_omp_matches_seq", exact_match);
}

void test_variants_2d_and_8d() {
    for (size_t dim : {size_t(2), size_t(8)}) {
        const ttss::Dataset ds = ttss::generate_gaussian_blobs(5000, dim, 8, 42, 1.0, 20.0);

        for (ttss::InitMethod init_m : {ttss::InitMethod::RANDOM, ttss::InitMethod::KMEANS_PP}) {
            ttss::KMeansConfig base_cfg;
            base_cfg.k = 8;
            base_cfg.max_iters = 50;
            base_cfg.tol = 1e-6;
            base_cfg.seed = 42;
            base_cfg.init = init_m;
            base_cfg.method = ttss::KMeansMethod::SEQ;

            const ttss::KMeansResult seq_res = ttss::kmeans_seq(ds, base_cfg);

            for (ttss::KMeansMethod m : {ttss::KMeansMethod::OMP_LOCAL_DET,
                                         ttss::KMeansMethod::OMP_CRITICAL,
                                         ttss::KMeansMethod::OMP_ATOMIC}) {
                for (ttss::OmpSched sc : {ttss::OmpSched::STATIC,
                                          ttss::OmpSched::DYNAMIC,
                                          ttss::OmpSched::GUIDED}) {
                    for (int t : {1, 2, 4, 8, 16}) {
                        ttss::KMeansConfig cfg = base_cfg;
                        cfg.method = m;
                        cfg.sched = sc;
                        cfg.num_threads = t;
                        const ttss::KMeansResult par_res = ttss::kmeans_omp(ds, cfg);

                        const size_t mismatches = count_mismatches(seq_res.labels, par_res.labels);
                        const double rel_err = std::fabs(par_res.inertia - seq_res.inertia) /
                                               std::max(seq_res.inertia, 1e-12);
                        if (mismatches != 0 || rel_err > 1e-9) {
                            std::cerr << "[FAIL] variant d=" << dim
                                      << " init=" << static_cast<int>(init_m)
                                      << " method=" << static_cast<int>(m)
                                      << " sched=" << static_cast<int>(sc)
                                      << " t=" << t
                                      << " mismatches=" << mismatches
                                      << " rel_err=" << rel_err << "\n";
                            ++g_failed;
                            return;
                        }
                    }
                }
            }
        }
    }
    check_true("variants_2d_8d_0_mismatches_all_methods_scheds_1_to_16_threads", true);
}

void test_empty_cluster_and_edge_cases() {
    // 1. All identical points -> forces empty clusters, must not produce NaN/Inf
    ttss::Dataset dup_ds;
    dup_ds.n = 120;
    dup_ds.d = 3;
    dup_ds.data.assign(dup_ds.n * dup_ds.d, 5.0);

    ttss::KMeansConfig dup_cfg;
    dup_cfg.k = 4;
    dup_cfg.max_iters = 10;
    dup_cfg.seed = 42;
    dup_cfg.init = ttss::InitMethod::RANDOM;
    dup_cfg.method = ttss::KMeansMethod::SEQ;

    const ttss::KMeansResult dup_seq = ttss::kmeans_seq(dup_ds, dup_cfg);
    dup_cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
    dup_cfg.num_threads = 4;
    const ttss::KMeansResult dup_omp = ttss::kmeans_omp(dup_ds, dup_cfg);

    bool all_finite = std::isfinite(dup_seq.inertia) && std::isfinite(dup_omp.inertia);
    for (double v : dup_seq.centroids) {
        all_finite = all_finite && std::isfinite(v);
    }
    for (double v : dup_omp.centroids) {
        all_finite = all_finite && std::isfinite(v);
    }
    check_true("empty_cluster_identical_points_no_nan", all_finite);
    expect_near("empty_cluster_zero_inertia", dup_omp.inertia, 0.0);

    // 2. K == 1 -> centroid equals exact mean of dataset
    const ttss::Dataset sample = ttss::load_dataset_csv("data/sample_kmeans_2d.csv");
    ttss::KMeansConfig k1_cfg;
    k1_cfg.k = 1;
    k1_cfg.max_iters = 10;
    k1_cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
    k1_cfg.num_threads = 4;
    const ttss::KMeansResult k1_res = ttss::kmeans_omp(sample, k1_cfg);
    // Mean of sample: x = (0*4 + 10*4 + 0*4)/12 = 10/3, y = (0*4 + 0*4 + 10*4)/12 = 10/3
    expect_near("k1_centroid_x", k1_res.centroids[0], 10.0 / 3.0);
    expect_near("k1_centroid_y", k1_res.centroids[1], 10.0 / 3.0);

    // 3. K == N -> inertia must be 0
    ttss::KMeansConfig kn_cfg;
    kn_cfg.k = static_cast<int>(sample.n);
    kn_cfg.max_iters = 10;
    kn_cfg.init = ttss::InitMethod::RANDOM;
    kn_cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
    kn_cfg.num_threads = 4;
    const ttss::KMeansResult kn_res = ttss::kmeans_omp(sample, kn_cfg);
    expect_near("k_equals_n_zero_inertia", kn_res.inertia, 0.0);

    // 4. Invalid arguments throw std::invalid_argument
    bool threw_empty = false;
    try {
        ttss::Dataset empty_ds;
        (void)ttss::kmeans_omp(empty_ds, dup_cfg);
    } catch (const std::invalid_argument&) {
        threw_empty = true;
    }
    check_true("invalid_empty_dataset_throws", threw_empty);

    bool threw_k = false;
    try {
        ttss::KMeansConfig bad_cfg = k1_cfg;
        bad_cfg.k = static_cast<int>(sample.n) + 1;
        (void)ttss::kmeans_omp(sample, bad_cfg);
    } catch (const std::invalid_argument&) {
        threw_k = true;
    }
    check_true("invalid_k_gt_n_throws", threw_k);
}

void test_kmeans_pp_vs_random_quality() {
    // 12 well-separated clusters: K-Means++ finds optimal SSE consistently,
    // while Random init often picks colliding centers and gets worse SSE.
    const ttss::Dataset ds = ttss::generate_gaussian_blobs(1200, 4, 12, 99, 0.3, 50.0);

    double sum_random_sse = 0.0;
    double sum_kpp_sse = 0.0;
    const int num_seeds = 10;

    for (int s = 1; s <= num_seeds; ++s) {
        ttss::KMeansConfig cfg;
        cfg.k = 12;
        cfg.max_iters = 50;
        cfg.tol = 1e-6;
        cfg.seed = static_cast<uint64_t>(s);
        cfg.method = ttss::KMeansMethod::OMP_LOCAL_DET;
        cfg.num_threads = 4;

        cfg.init = ttss::InitMethod::RANDOM;
        sum_random_sse += ttss::kmeans_omp(ds, cfg).inertia;

        cfg.init = ttss::InitMethod::KMEANS_PP;
        sum_kpp_sse += ttss::kmeans_omp(ds, cfg).inertia;
    }

    const double avg_random = sum_random_sse / num_seeds;
    const double avg_kpp = sum_kpp_sse / num_seeds;
    check_true("kmeans_pp_avg_inertia_le_random",
               avg_kpp <= avg_random + 1e-9,
               "avg_kpp=" + std::to_string(avg_kpp) + ", avg_random=" + std::to_string(avg_random));
}

}  // namespace

int main() {
    test_sample_csv_analytical();
    test_monotonic_inertia();
    test_variants_2d_and_8d();
    test_empty_cluster_and_edge_cases();
    test_kmeans_pp_vs_random_quality();

    if (g_failed == 0) {
        std::cout << "\nALL K-MEANS TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\nK-MEANS TESTS FAILED: " << g_failed << " failure(s).\n";
    return 1;
}
