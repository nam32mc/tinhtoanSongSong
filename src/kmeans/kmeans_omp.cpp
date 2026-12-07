#include "kmeans.hpp"
#include "../common/timer_stats.hpp"

#include <omp.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace ttss {

// Tinh binh phuong khoang cach giua 2 diem d chieu (khong can lay can bac 2)
static double squared_distance(const double* a, const double* b, int d) {
    double sum = 0.0;
    for (int j = 0; j < d; j++) {
        double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
}

// Pha 1a: Khoi tao K tam cum bang cach chon ngau nhien K diem khac nhau
static void init_random(const Dataset& ds, int k, std::mt19937_64& rng, std::vector<double>& centroids) {
    int n = (int)ds.n;
    int d = (int)ds.d;

    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) {
        idx[i] = i;
    }

    for (int c = 0; c < k; c++) {
        std::uniform_int_distribution<int> dist(c, n - 1);
        int pick = dist(rng);
        std::swap(idx[c], idx[pick]);

        int chosen = idx[c];
        for (int j = 0; j < d; j++) {
            centroids[c * d + j] = ds.data[chosen * d + j];
        }
    }
}

// Pha 1b: Khoi tao K tam cum bang K-Means++ (song song hoa buoc tinh khoang cach)
static void init_kmeans_pp(const Dataset& ds,
                           int k,
                           int threads,
                           std::mt19937_64& rng,
                           std::vector<double>& centroids) {
    int n = (int)ds.n;
    int d = (int)ds.d;

    // Chon tam dau tien ngau nhien
    std::uniform_int_distribution<int> first_dist(0, n - 1);
    int first = first_dist(rng);
    for (int j = 0; j < d; j++) {
        centroids[j] = ds.data[first * d + j];
    }

    std::vector<double> min_dist_sq(n, 1e300);

    // Chon lan luot cac tam tiep theo: diem cang xa cac tam cu thi xac suat cang cao
    for (int c = 1; c < k; c++) {
        const double* last_center = &centroids[(c - 1) * d];
        double sum_dist_sq = 0.0;

        #pragma omp parallel for num_threads(threads) reduction(+:sum_dist_sq)
        for (int i = 0; i < n; i++) {
            double dist_sq = squared_distance(&ds.data[i * d], last_center, d);
            if (dist_sq < min_dist_sq[i]) {
                min_dist_sq[i] = dist_sq;
            }
            sum_dist_sq += min_dist_sq[i];
        }

        int chosen = n - 1;
        if (sum_dist_sq <= 0.0) {
            chosen = first_dist(rng);
        } else {
            std::uniform_real_distribution<double> u_dist(0.0, sum_dist_sq);
            double target = u_dist(rng);
            double prefix = 0.0;
            for (int i = 0; i < n; i++) {
                prefix += min_dist_sq[i];
                if (prefix >= target) {
                    chosen = i;
                    break;
                }
            }
        }

        for (int j = 0; j < d; j++) {
            centroids[c * d + j] = ds.data[chosen * d + j];
        }
    }
}

KMeansResult kmeans_omp(const Dataset& ds, const KMeansConfig& cfg) {
    if (cfg.method == KMeansMethod::SEQ) {
        return kmeans_seq(ds, cfg);
    }

    Timer total_timer;

    if (ds.d == 0 || ds.n == 0) {
        throw std::invalid_argument("kmeans_omp: dataset must be non-empty");
    }
    if (cfg.k <= 0 || cfg.k > (int)ds.n) {
        throw std::invalid_argument("kmeans_omp: k must satisfy 1 <= k <= n");
    }
    if (cfg.max_iters <= 0) {
        throw std::invalid_argument("kmeans_omp: max_iters must be > 0");
    }

    int n = (int)ds.n;
    int d = (int)ds.d;
    int k = cfg.k;
    double tol_sq = cfg.tol * cfg.tol;
    int threads = (cfg.num_threads < 1) ? 1 : cfg.num_threads;

    KMeansResult res;
    res.labels.assign(n, -1);
    res.centroids.assign(k * d, 0.0);

    // 1. Khoi tao tam cum
    Timer init_timer;
    std::mt19937_64 rng(cfg.seed);
    if (cfg.init == InitMethod::RANDOM) {
        init_random(ds, k, rng, res.centroids);
    } else {
        init_kmeans_pp(ds, k, threads, rng, res.centroids);
    }
    res.init_centroids_ms = init_timer.elapsed_ms();

    std::vector<double> new_centroids(k * d, 0.0);
    std::vector<int> counts(k, 0);
    std::vector<double> point_dist_sq(n, 0.0);

    double total_assign_ms = 0.0;
    double total_update_ms = 0.0;

    // 2. Vong lap chinh cua K-Means (Lloyd)
    for (int iter = 1; iter <= cfg.max_iters; iter++) {
        // Buoc 2a: Chia deu N diem cho cac luong tim cum gan nhat
        Timer assign_timer;
        double inertia = 0.0;

        #pragma omp parallel for num_threads(threads) reduction(+:inertia)
        for (int i = 0; i < n; i++) {
            int best_cluster = 0;
            double best_dist = squared_distance(&ds.data[i * d], &res.centroids[0], d);

            for (int c = 1; c < k; c++) {
                double dist = squared_distance(&ds.data[i * d], &res.centroids[c * d], d);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cluster = c;
                }
            }

            res.labels[i] = best_cluster;
            point_dist_sq[i] = best_dist;
            inertia += best_dist;
        }
        res.inertia = inertia;
        total_assign_ms += assign_timer.elapsed_ms();

        // Buoc 2b: Cong don toa do cac diem theo cum de tinh tam moi
        Timer update_timer;
        for (int x = 0; x < k * d; x++) new_centroids[x] = 0.0;
        for (int c = 0; c < k; c++) counts[c] = 0;

        #pragma omp parallel num_threads(threads)
        {
            std::vector<double> local_sums(k * d, 0.0);
            std::vector<int> local_counts(k, 0);

            #pragma omp for
            for (int i = 0; i < n; i++) {
                int c = res.labels[i];
                local_counts[c]++;
                for (int j = 0; j < d; j++) {
                    local_sums[c * d + j] += ds.data[i * d + j];
                }
            }

            // Gop ket qua cuc bo cua tung luong vao mang chung
            #pragma omp critical
            {
                for (int c = 0; c < k; c++) {
                    counts[c] += local_counts[c];
                }
                for (int x = 0; x < k * d; x++) {
                    new_centroids[x] += local_sums[x];
                }
            }
        }

        // Buoc 2c: Chia trung binh ra tam moi & kiem tra hoi tu
        double max_shift_sq = 0.0;
        for (int c = 0; c < k; c++) {
            if (counts[c] > 0) {
                for (int j = 0; j < d; j++) {
                    new_centroids[c * d + j] /= counts[c];
                }
            } else {
                // Neu cum bi rong, chon diem xa tam nhat lam tam moi de tranh loi chia 0
                int farthest = 0;
                double max_d2 = -1.0;
                for (int i = 0; i < n; i++) {
                    if (point_dist_sq[i] > max_d2) {
                        max_d2 = point_dist_sq[i];
                        farthest = i;
                    }
                }
                for (int j = 0; j < d; j++) {
                    new_centroids[c * d + j] = ds.data[farthest * d + j];
                }
                point_dist_sq[farthest] = 0.0;
            }

            double shift_sq = squared_distance(&res.centroids[c * d], &new_centroids[c * d], d);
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

    // 3. Tinh lai Inertia cuoi cung theo bo tam moi nhat
    Timer final_timer;
    double final_inertia = 0.0;
    #pragma omp parallel for num_threads(threads) reduction(+:final_inertia)
    for (int i = 0; i < n; i++) {
        int c = res.labels[i];
        final_inertia += squared_distance(&ds.data[i * d], &res.centroids[c * d], d);
    }
    total_assign_ms += final_timer.elapsed_ms();

    res.inertia = final_inertia;
    res.assign_ms = total_assign_ms;
    res.update_ms = total_update_ms;
    res.compute_ms = res.init_centroids_ms + res.assign_ms + res.update_ms;
    res.total_ms = total_timer.elapsed_ms();

    return res;
}

}  // namespace ttss
