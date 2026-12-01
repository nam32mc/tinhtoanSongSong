#ifndef TTSS_KMEANS_KMEANS_HPP
#define TTSS_KMEANS_KMEANS_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ttss {

#ifndef TTSS_OMP_SCHED_DEFINED
#define TTSS_OMP_SCHED_DEFINED
enum class OmpSched { STATIC, DYNAMIC, GUIDED };
#endif

enum class InitMethod { RANDOM, KMEANS_PP };

enum class KMeansMethod {
    SEQ,
    OMP_LOCAL_DET,
    OMP_CRITICAL,
    OMP_ATOMIC
};

struct Dataset {
    size_t n = 0;
    size_t d = 0;
    std::vector<double> data;  // Mang phang kich thuoc n * d: data[i * d + j]
};

struct KMeansConfig {
    int k = 10;
    int max_iters = 50;
    int num_threads = 1;
    double tol = 1e-6;
    uint64_t seed = 42;
    InitMethod init = InitMethod::KMEANS_PP;
    KMeansMethod method = KMeansMethod::SEQ;
    OmpSched sched = OmpSched::STATIC;
    int chunk = 0;  // 0 = mac dinh cua OpenMP
};

struct KMeansResult {
    std::vector<int> labels;
    std::vector<double> centroids;  // Mang phang kich thuoc k * d
    int iterations = 0;
    bool converged = false;
    double inertia = 0.0;  // WCSS / SSE
    double init_centroids_ms = 0.0;
    double assign_ms = 0.0;
    double update_ms = 0.0;
    double compute_ms = 0.0;
    double total_ms = 0.0;
};

// TV2 cai dat trong kmeans_data.cpp:
// Sinh du lieu Gaussian blobs co the tai lap 100% theo seed
Dataset generate_gaussian_blobs(size_t n,
                                size_t d,
                                int k,
                                uint64_t seed,
                                double cluster_std = 1.0,
                                double center_box = 20.0);

// Doc du lieu tu file CSV (tu dong bo qua dong tieu de neu co, do rieng io_ms)
Dataset load_dataset_csv(const std::string& filepath, double* io_ms = nullptr);

// TV2 cai dat trong kmeans_seq.cpp (Commit #4):
KMeansResult kmeans_seq(const Dataset& ds, const KMeansConfig& cfg);

// TV1 cai dat trong kmeans_omp.cpp (Commit #7):
KMeansResult kmeans_omp(const Dataset& ds, const KMeansConfig& cfg);

}  // namespace ttss

#endif  // TTSS_KMEANS_KMEANS_HPP