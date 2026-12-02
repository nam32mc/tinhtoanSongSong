#include "kmeans.hpp"
#include "../common/timer_stats.hpp"

#include <omp.h>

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

// Can chinh 64 bytes (1 cache line) de triet tieu False Sharing giua cac luong
struct alignas(64) PaddedDouble {
    double value = 0.0;
};

struct alignas(64) ThreadAccum {
    std::vector<double> sums;
    std::vector<size_t> counts;
};

void init_centroids_random(const Dataset& ds,
                           int k,
                           std::mt19937_64& rng,
                           std::vector<double>& centroids) {
    const size_t n = ds.n;
    const size_t d = ds.d;
    const size_t kk = static_cast<size_t>(k);

    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    // Fisher-Yates partial shuffle giong het kmeans_seq de dam bao tai lap 100%
    for (size_t c = 0; c < kk; ++c) {
        std::uniform_int_distribution<size_t> dist(c, n - 1);
        std::swap(indices[c], indices[dist(rng)]);
        const size_t idx = indices[c];
        std::copy_n(&ds.data[idx * d], d, &centroids[c * d]);
    }
}

void init_centroids_kmeans_pp_omp(const Dataset& ds,
                                  int k,
                                  int threads,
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
    std::vector<PaddedDouble> partial_sums(static_cast<size_t>(threads));

    // 2. Song song hoa buoc cap nhat khoang cach binh phuong D(x)^2
    for (size_t c = 1; c < kk; ++c) {
        const double* last_centroid = &centroids[(c - 1) * d];

        #pragma omp parallel num_threads(threads)
        {
            const int tid = omp_get_thread_num();
            double local_sum = 0.0;

            #pragma omp for schedule(static) nowait
            for (size_t i = 0; i < n; ++i) {
                const double dist_sq = squared_distance(&ds.data[i * d], last_centroid, d);
                if (dist_sq < min_dist_sq[i]) {
                    min_dist_sq[i] = dist_sq;
                }
                local_sum += min_dist_sq[i];
            }

            partial_sums[static_cast<size_t>(tid)].value = local_sum;
        }

        double sum_dist_sq = 0.0;
        for (int t = 0; t < threads; ++t) {
            sum_dist_sq += partial_sums[static_cast<size_t>(t)].value;
        }

        size_t chosen = 0;
        if (sum_dist_sq <= 0.0) {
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

double assign_clusters_omp(const Dataset& ds,
                           const std::vector<double>& centroids,
                           size_t kk,
                           int threads,
                           OmpSched sched,
                           int chunk,
                           std::vector<int>& labels,
                           std::vector<double>& point_dist_sq) {
    const size_t n = ds.n;
    const size_t d = ds.d;
    double inertia = 0.0;

    auto assign_one = [&](size_t i) -> double {
        const double* pt = &ds.data[i * d];
        double best_dist_sq = std::numeric_limits<double>::max();
        int best_cluster = 0;

        for (size_t c = 0; c < kk; ++c) {
            const double dist_sq = squared_distance(pt, &centroids[c * d], d);
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_cluster = static_cast<int>(c);
            }
        }

        labels[i] = best_cluster;
        point_dist_sq[i] = best_dist_sq;
        return best_dist_sq;
    };

    switch (sched) {
        case OmpSched::STATIC:
            #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:inertia)
            for (size_t i = 0; i < n; ++i) {
                inertia += assign_one(i);
            }
            break;

        case OmpSched::DYNAMIC:
            #pragma omp parallel for num_threads(threads) schedule(dynamic, chunk) reduction(+:inertia)
            for (size_t i = 0; i < n; ++i) {
                inertia += assign_one(i);
            }
            break;

        case OmpSched::GUIDED:
            #pragma omp parallel for num_threads(threads) schedule(guided) reduction(+:inertia)
            for (size_t i = 0; i < n; ++i) {
                inertia += assign_one(i);
            }
            break;
    }

    return inertia;
}

// Phuong an 1 (Toi uu chinh - Xac dinh 100%):
// Buffer cuc bo cap phat san ngoai vong lap, can chinh 64B chong False Sharing,
// cong gop theo thu tu co dinh tid = 0..T-1 (khong dung critical/atomic).
void accumulate_local_det(const Dataset& ds,
                          const std::vector<int>& labels,
                          size_t kk,
                          int threads,
                          OmpSched sched,
                          int chunk,
                          std::vector<ThreadAccum>& accum,
                          std::vector<double>& new_centroids,
                          std::vector<size_t>& counts) {
    const size_t n = ds.n;
    const size_t d = ds.d;

    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num();
        auto& my_sums = accum[static_cast<size_t>(tid)].sums;
        auto& my_counts = accum[static_cast<size_t>(tid)].counts;
        std::fill(my_sums.begin(), my_sums.end(), 0.0);
        std::fill(my_counts.begin(), my_counts.end(), 0);

        auto accum_one = [&](size_t i) {
            const size_t c = static_cast<size_t>(labels[i]);
            ++my_counts[c];
            const double* pt = &ds.data[i * d];
            double* sum_ptr = &my_sums[c * d];
            for (size_t j = 0; j < d; ++j) {
                sum_ptr[j] += pt[j];
            }
        };

        switch (sched) {
            case OmpSched::STATIC:
                #pragma omp for schedule(static) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;

            case OmpSched::DYNAMIC:
                #pragma omp for schedule(dynamic, chunk) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;

            case OmpSched::GUIDED:
                #pragma omp for schedule(guided) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;
        }
    }

    // Cong gop tuan tu theo thu tu co dinh tid = 0..T-1
    for (int t = 0; t < threads; ++t) {
        const auto& t_sums = accum[static_cast<size_t>(t)].sums;
        const auto& t_counts = accum[static_cast<size_t>(t)].counts;
        for (size_t c = 0; c < kk; ++c) {
            counts[c] += t_counts[c];
        }
        const size_t total_elems = kk * d;
        for (size_t idx = 0; idx < total_elems; ++idx) {
            new_centroids[idx] += t_sums[idx];
        }
    }
}

// Phuong an 2 (Doi chung): Local accumulation + #pragma omp critical merge
void accumulate_critical(const Dataset& ds,
                         const std::vector<int>& labels,
                         size_t kk,
                         int threads,
                         OmpSched sched,
                         int chunk,
                         std::vector<double>& new_centroids,
                         std::vector<size_t>& counts) {
    const size_t n = ds.n;
    const size_t d = ds.d;

    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> local_sums(kk * d, 0.0);
        std::vector<size_t> local_counts(kk, 0);

        auto accum_one = [&](size_t i) {
            const size_t c = static_cast<size_t>(labels[i]);
            ++local_counts[c];
            const double* pt = &ds.data[i * d];
            double* sum_ptr = &local_sums[c * d];
            for (size_t j = 0; j < d; ++j) {
                sum_ptr[j] += pt[j];
            }
        };

        switch (sched) {
            case OmpSched::STATIC:
                #pragma omp for schedule(static) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;

            case OmpSched::DYNAMIC:
                #pragma omp for schedule(dynamic, chunk) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;

            case OmpSched::GUIDED:
                #pragma omp for schedule(guided) nowait
                for (size_t i = 0; i < n; ++i) {
                    accum_one(i);
                }
                break;
        }

        #pragma omp critical
        {
            for (size_t c = 0; c < kk; ++c) {
                counts[c] += local_counts[c];
            }
            const size_t total_elems = kk * d;
            for (size_t idx = 0; idx < total_elems; ++idx) {
                new_centroids[idx] += local_sums[idx];
            }
        }
    }
}

// Phuong an 3 (Doi chung tranh chap cao): Cap nhat truc tiep bang #pragma omp atomic
void accumulate_atomic(const Dataset& ds,
                       const std::vector<int>& labels,
                       int threads,
                       OmpSched sched,
                       int chunk,
                       std::vector<double>& new_centroids,
                       std::vector<size_t>& counts) {
    const size_t n = ds.n;
    const size_t d = ds.d;

    auto accum_one = [&](size_t i) {
        const size_t c = static_cast<size_t>(labels[i]);
        #pragma omp atomic
        counts[c] += 1;

        const double* pt = &ds.data[i * d];
        double* sum_ptr = &new_centroids[c * d];
        for (size_t j = 0; j < d; ++j) {
            const double val = pt[j];
            #pragma omp atomic
            sum_ptr[j] += val;
        }
    };

    switch (sched) {
        case OmpSched::STATIC:
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (size_t i = 0; i < n; ++i) {
                accum_one(i);
            }
            break;

        case OmpSched::DYNAMIC:
            #pragma omp parallel for num_threads(threads) schedule(dynamic, chunk)
            for (size_t i = 0; i < n; ++i) {
                accum_one(i);
            }
            break;

        case OmpSched::GUIDED:
            #pragma omp parallel for num_threads(threads) schedule(guided)
            for (size_t i = 0; i < n; ++i) {
                accum_one(i);
            }
            break;
    }
}

}  // namespace

KMeansResult kmeans_omp(const Dataset& ds, const KMeansConfig& cfg) {
    if (cfg.method == KMeansMethod::SEQ) {
        return kmeans_seq(ds, cfg);
    }

    Timer total_timer;

    if (ds.d == 0 || ds.n == 0) {
        throw std::invalid_argument("kmeans_omp: dataset must be non-empty");
    }
    if (cfg.k <= 0 || static_cast<size_t>(cfg.k) > ds.n) {
        throw std::invalid_argument("kmeans_omp: k must satisfy 1 <= k <= n");
    }
    if (cfg.max_iters <= 0) {
        throw std::invalid_argument("kmeans_omp: max_iters must be > 0");
    }

    const size_t n = ds.n;
    const size_t d = ds.d;
    const size_t kk = static_cast<size_t>(cfg.k);
    const double tol_sq = cfg.tol * cfg.tol;
    const int threads = (cfg.num_threads < 1) ? 1 : cfg.num_threads;
    const int safe_chunk = (cfg.chunk > 0) ? cfg.chunk : 1024;

    KMeansResult res;
    res.labels.assign(n, -1);
    res.centroids.assign(kk * d, 0.0);

    // Pha 1: Khoi tao tam cum
    Timer init_timer;
    std::mt19937_64 rng(cfg.seed);
    if (cfg.init == InitMethod::RANDOM) {
        init_centroids_random(ds, cfg.k, rng, res.centroids);
    } else {
        init_centroids_kmeans_pp_omp(ds, cfg.k, threads, rng, res.centroids);
    }
    res.init_centroids_ms = init_timer.elapsed_ms();

    // Cap phat san toan bo bo dem ngoai vong lap iter
    std::vector<double> new_centroids(kk * d, 0.0);
    std::vector<size_t> counts(kk, 0);
    std::vector<double> point_dist_sq(n, 0.0);

    std::vector<ThreadAccum> thread_accum;
    if (cfg.method == KMeansMethod::OMP_LOCAL_DET) {
        thread_accum.resize(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            thread_accum[static_cast<size_t>(t)].sums.assign(kk * d, 0.0);
            thread_accum[static_cast<size_t>(t)].counts.assign(kk, 0);
        }
    }

    double total_assign_ms = 0.0;
    double total_update_ms = 0.0;

    // Pha 2: Vong lap Lloyd (Gan cum song song + Cap nhat tam song song)
    for (int iter = 1; iter <= cfg.max_iters; ++iter) {
        // 2a. Pha gan cum (Assignment)
        Timer assign_timer;
        res.inertia = assign_clusters_omp(
            ds, res.centroids, kk, threads, cfg.sched, safe_chunk, res.labels, point_dist_sq);
        total_assign_ms += assign_timer.elapsed_ms();

        // 2b. Pha cap nhat tam (Update)
        Timer update_timer;
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        switch (cfg.method) {
            case KMeansMethod::OMP_LOCAL_DET:
                accumulate_local_det(ds, res.labels, kk, threads, cfg.sched, safe_chunk,
                                     thread_accum, new_centroids, counts);
                break;

            case KMeansMethod::OMP_CRITICAL:
                accumulate_critical(ds, res.labels, kk, threads, cfg.sched, safe_chunk,
                                    new_centroids, counts);
                break;

            case KMeansMethod::OMP_ATOMIC:
                accumulate_atomic(ds, res.labels, threads, cfg.sched, safe_chunk,
                                  new_centroids, counts);
                break;

            case KMeansMethod::SEQ:
                break;
        }

        double max_shift_sq = 0.0;
        for (size_t c = 0; c < kk; ++c) {
            if (counts[c] > 0) {
                const double inv_count = 1.0 / static_cast<double>(counts[c]);
                for (size_t j = 0; j < d; ++j) {
                    new_centroids[c * d + j] *= inv_count;
                }
            } else {
                // Xu ly cum rong giong het kmeans_seq de dam bao tinh nhat quan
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

    // Tinh lai Inertia cuoi cung theo tam moi nhat (dong nhat voi kmeans_seq)
    Timer final_eval_timer;
    double final_inertia = 0.0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:final_inertia)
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
