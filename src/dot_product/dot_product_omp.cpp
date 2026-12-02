#include "dot_product.hpp"

#include <omp.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ttss {

namespace {

// Can chinh 64 bytes (1 cache line) de triet tieu False Sharing
struct alignas(64) PaddedDouble {
    double value = 0.0;
};

double dot_omp_reduction(const std::vector<double>& a,
                         const std::vector<double>& b,
                         int num_threads,
                         OmpSched sched,
                         int chunk) {
    const std::size_t n = a.size();
    double sum = 0.0;

    switch (sched) {
        case OmpSched::STATIC:
            #pragma omp parallel for num_threads(num_threads) schedule(static) reduction(+:sum)
            for (std::size_t i = 0; i < n; ++i) {
                sum += a[i] * b[i];
            }
            break;

        case OmpSched::DYNAMIC:
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, chunk) reduction(+:sum)
            for (std::size_t i = 0; i < n; ++i) {
                sum += a[i] * b[i];
            }
            break;

        case OmpSched::GUIDED:
            #pragma omp parallel for num_threads(num_threads) schedule(guided) reduction(+:sum)
            for (std::size_t i = 0; i < n; ++i) {
                sum += a[i] * b[i];
            }
            break;
    }

    return sum;
}

double dot_omp_local_padded(const std::vector<double>& a,
                            const std::vector<double>& b,
                            int num_threads,
                            OmpSched sched,
                            int chunk) {
    const std::size_t n = a.size();
    std::vector<PaddedDouble> partial(static_cast<std::size_t>(num_threads));

    #pragma omp parallel num_threads(num_threads)
    {
        const int tid = omp_get_thread_num();
        double local_sum = 0.0;

        switch (sched) {
            case OmpSched::STATIC:
                #pragma omp for schedule(static) nowait
                for (std::size_t i = 0; i < n; ++i) {
                    local_sum += a[i] * b[i];
                }
                break;

            case OmpSched::DYNAMIC:
                #pragma omp for schedule(dynamic, chunk) nowait
                for (std::size_t i = 0; i < n; ++i) {
                    local_sum += a[i] * b[i];
                }
                break;

            case OmpSched::GUIDED:
                #pragma omp for schedule(guided) nowait
                for (std::size_t i = 0; i < n; ++i) {
                    local_sum += a[i] * b[i];
                }
                break;
        }

        partial[static_cast<std::size_t>(tid)].value = local_sum;
    }

    // Cong gop tuan tu theo thu tu co dinh tid = 0..T-1
    double total = 0.0;
    for (int t = 0; t < num_threads; ++t) {
        total += partial[static_cast<std::size_t>(t)].value;
    }
    return total;
}

double dot_omp_atomic(const std::vector<double>& a,
                      const std::vector<double>& b,
                      int num_threads,
                      OmpSched sched,
                      int chunk) {
    const std::size_t n = a.size();
    double sum = 0.0;

    switch (sched) {
        case OmpSched::STATIC:
            #pragma omp parallel for num_threads(num_threads) schedule(static)
            for (std::size_t i = 0; i < n; ++i) {
                const double prod = a[i] * b[i];
                #pragma omp atomic
                sum += prod;
            }
            break;

        case OmpSched::DYNAMIC:
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, chunk)
            for (std::size_t i = 0; i < n; ++i) {
                const double prod = a[i] * b[i];
                #pragma omp atomic
                sum += prod;
            }
            break;

        case OmpSched::GUIDED:
            #pragma omp parallel for num_threads(num_threads) schedule(guided)
            for (std::size_t i = 0; i < n; ++i) {
                const double prod = a[i] * b[i];
                #pragma omp atomic
                sum += prod;
            }
            break;
    }

    return sum;
}

}  // namespace

double dot_product_omp(const std::vector<double>& a,
                       const std::vector<double>& b,
                       int num_threads,
                       DotMethod method,
                       OmpSched sched,
                       int chunk) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_product_omp: vectors must have the same length");
    }
    if (a.empty()) {
        return 0.0;
    }
    if (method == DotMethod::SEQ) {
        return dot_product_seq(a, b);
    }

    const int threads = (num_threads < 1) ? 1 : num_threads;
    const int safe_chunk = (chunk < 1) ? 4096 : chunk;

    switch (method) {
        case DotMethod::OMP_REDUCTION:
            return dot_omp_reduction(a, b, threads, sched, safe_chunk);
        case DotMethod::OMP_LOCAL_PADDED:
            return dot_omp_local_padded(a, b, threads, sched, safe_chunk);
        case DotMethod::OMP_ATOMIC:
            return dot_omp_atomic(a, b, threads, sched, safe_chunk);
        case DotMethod::SEQ:
            return dot_product_seq(a, b);
    }

    throw std::invalid_argument("dot_product_omp: unknown DotMethod");
}

}  // namespace ttss