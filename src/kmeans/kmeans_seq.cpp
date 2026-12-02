#include "kmeans.hpp"
#include "../common/timer_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ttss {

namespace {

inline double squared_distance(const double* a, const double* b, size_t d) {
    double dist_sq = 0.0;
    for (size_t j = 0; j < d; ++j) {
        const double diff = a[j] - b[j];
        dist_sq += diff * diff;
    }
    return dist_sq;
}

void init_centroids_random(const Dataset& ds,
                           int k,
                           std::mt19937_64& rng,
                           std::vector<double>& centroids) {
    const size_t n = ds.n;
    const size_t d = ds.d;
    const size_t kk = static_cast<size_t>(k);

    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    // Fisher-Yates partial shuffle de chon k diem khong trung nhau
    for (size_t c = 0; c < kk; ++c) {
        std::uniform_int_distribution<size_t> dist(c, n - 1);
        std::swap(indices[c], indices[dist(rng)]);
        const size_t idx = indices[c];
        std::copy_n(&ds.data[idx * d], d, &centroids[c * d]);
    }
}

void init_centroids_kmeans_pp(const Dataset& ds,
                              int k,
                              std::mt19937_64& rng,
                              std::vector<double>& centroids) {
    const size_t n = ds.n;
    const size_t d = ds.d;
    const size_t kk = static_cast<size_t>(k);

    // 1. Chon tam dau tien ngau nhien deu
    std::uniform_int_distribution<size_t> first_dist(0, n - 1);
    const size_t first_idx = first_dist(rng);
    std::copy_n(&ds.data[first_idx * d], d, &centroids[0]);

    std::vector<double> min_dist_sq(n, std::numeric_limits<double>::max());

    // 2. Chon cac tam tiep theo voi xac suat ti le D(x)^2
    for (size_t c = 1; c < kk; ++c) {
        const double* last_centroid = &centroids[(c - 1) * d];
        double sum_dist_sq = 0.0;

        for (size_t i = 0; i < n; ++i) {
            const double dist_sq = squared_distance(&ds.data[i * d], last_centroid, d);
            if (dist_sq < min_dist_sq[i]) {
                min_dist_sq[i] = dist_sq;
            }
            sum_dist_sq += min_dist_sq[i];
        }

        size_t chosen = 0;
        if (sum_dist_sq <= 0.0) {
            // Truong hop cac diem trung nhau hoan toan
            chosen = first_dist(rng);
        } else {
            std::uniform_real_distribution<double> u_dist(0.0, sum_dist_sq);
            const double target = u_dist(rng);
            double prefix = 0.0;
            chosen = n - 1;
            for (size_t i = 0; i < n; ++i) {
                prefix += min_dist_sq[i];
                if (prefix >= target) {
                    chosen = i;
                    break;
                }
            }
        }

        std::copy_n(&ds.data[chosen * d], d, &centroids[c * d]);
    }
}

}  // namespace

KMeansResult kmeans_seq(const Dataset& ds, const KMeansConfig& cfg) {
    Timer total_timer;

    if (ds.d == 0 || ds.n == 0) {
        throw std::invalid_argument("kmeans_seq: dataset must be non-empty");
    }
    if (cfg.k <= 0 || static_cast<size_t>(cfg.k) > ds.n) {
        throw std::invalid_argument("kmeans_seq: k must satisfy 1 <= k <= n");
    }
    if (cfg.max_iters <= 0) {
        throw std::invalid_argument("kmeans_seq: max_iters must be > 0");
    }

    const size_t n = ds.n;
    const size_t d = ds.d;
    const size_t kk = static_cast<size_t>(cfg.k);
    const double tol_sq = cfg.tol * cfg.tol;

    KMeansResult res;
    res.labels.assign(n, -1);
    res.centroids.assign(kk * d, 0.0);

    // Pha 1: Khoi tao tam cum
    Timer init_timer;
    std::mt19937_64 rng(cfg.seed);
    if (cfg.init == InitMethod::RANDOM) {
        init_centroids_random(ds, cfg.k, rng, res.centroids);
    } else {
        init_centroids_kmeans_pp(ds, cfg.k, rng, res.centroids);
    }
    res.init_centroids_ms = init_timer.elapsed_ms();

    // Cap phat bo dem ngoai vong lap
    std::vector<double> new_centroids(kk * d, 0.0);
    std::vector<size_t> counts(kk, 0);
    std::vector<double> point_dist_sq(n, 0.0);

    double total_assign_ms = 0.0;
    double total_update_ms = 0.0;

    // Pha 2: Vong lap Lloyd (Gan cum + Cap nhat tam)
    for (int iter = 1; iter <= cfg.max_iters; ++iter) {
        // 2a. Pha gan cum (Assignment)
        Timer assign_timer;
        double inertia = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double* pt = &ds.data[i * d];
            double best_dist_sq = std::numeric_limits<double>::max();
            int best_cluster = 0;

            for (size_t c = 0; c < kk; ++c) {
                const double dist_sq = squared_distance(pt, &res.centroids[c * d], d);
                if (dist_sq < best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_cluster = static_cast<int>(c);
                }
            }

            res.labels[i] = best_cluster;
            point_dist_sq[i] = best_dist_sq;
            inertia += best_dist_sq;
        }
        total_assign_ms += assign_timer.elapsed_ms();
        res.inertia = inertia;

        // 2b. Pha cap nhat tam (Update)
        Timer update_timer;
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < n; ++i) {
            const size_t c = static_cast<size_t>(res.labels[i]);
            ++counts[c];
            const double* pt = &ds.data[i * d];
            double* sum_ptr = &new_centroids[c * d];
            for (size_t j = 0; j < d; ++j) {
                sum_ptr[j] += pt[j];
            }
        }

        double max_shift_sq = 0.0;
        for (size_t c = 0; c < kk; ++c) {
            if (counts[c] > 0) {
                const double inv_count = 1.0 / static_cast<double>(counts[c]);
                for (size_t j = 0; j < d; ++j) {
                    new_centroids[c * d + j] *= inv_count;
                }
            } else {
                // Xu ly cum rong an toan (khong chia cho 0 / NaN):
                // Chon diem co khoang cach binh phuong lon nhat lam tam moi
                size_t farthest_idx = 0;
                double max_d2 = -1.0;
                for (size_t i = 0; i < n; ++i) {
                    if (point_dist_sq[i] > max_d2) {
                        max_d2 = point_dist_sq[i];
                        farthest_idx = i;
                    }
                }
                std::copy_n(&ds.data[farthest_idx * d], d, &new_centroids[c * d]);
                point_dist_sq[farthest_idx] = 0.0;
            }

            const double shift_sq =
                squared_distance(&res.centroids[c * d], &new_centroids[c * d], d);
            if (shift_sq > max_shift_sq) {
                max_shift_sq = shift_sq;
            }
        }

        res.centroids.swap(new_centroids);
        total_update_ms += update_timer.elapsed_ms();

        res.iterations = iter;
        if (max_shift_sq <= tol_sq) {
            res.converged = true;
            break;
        }
    }

    // Tinh lai Inertia cuoi cung theo tam moi nhat sau khi hoi tu
    Timer final_eval_timer;
    double final_inertia = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t c = static_cast<size_t>(res.labels[i]);
        final_inertia += squared_distance(&ds.data[i * d], &res.centroids[c * d], d);
    }
    total_assign_ms += final_eval_timer.elapsed_ms();
    res.inertia = final_inertia;

    res.assign_ms = total_assign_ms;
    res.update_ms = total_update_ms;
    res.compute_ms = res.init_centroids_ms + res.assign_ms + res.update_ms;
    res.total_ms = total_timer.elapsed_ms();

    return res;
}

}  // namespace ttss