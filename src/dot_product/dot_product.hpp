#ifndef TTSS_DOT_PRODUCT_HPP
#define TTSS_DOT_PRODUCT_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ttss {

enum class DotMethod {
    SEQ,
    OMP_REDUCTION,
    OMP_LOCAL_PADDED,
    OMP_ATOMIC
};

enum class OmpSched {
    STATIC,
    DYNAMIC,
    GUIDED
};

inline std::string to_string(DotMethod method) {
    switch (method) {
        case DotMethod::SEQ:              return "seq";
        case DotMethod::OMP_REDUCTION:    return "omp_reduction";
        case DotMethod::OMP_LOCAL_PADDED: return "omp_local_padded";
        case DotMethod::OMP_ATOMIC:       return "omp_atomic";
    }
    return "unknown";
}

inline std::string to_string(OmpSched sched) {
    switch (sched) {
        case OmpSched::STATIC:  return "static";
        case OmpSched::DYNAMIC: return "dynamic";
        case OmpSched::GUIDED:  return "guided";
    }
    return "unknown";
}

// ============================================================================
// TV1 (dot_product_seq.cpp): Data generation, CSV loader & sequential baseline
// ============================================================================

// Generates two reproducible vectors of length n with values in [-1.0, 1.0].
void generate_vectors(std::vector<double>& a,
                      std::vector<double>& b,
                      std::size_t n,
                      std::uint64_t seed);

// Loads two vectors from a 2-column CSV file (optional header "a,b").
// Returns true on success, false if file cannot be opened or has no valid rows.
bool load_vectors_csv(const std::string& path,
                      std::vector<double>& a,
                      std::vector<double>& b);

// Sequential O(N) dot product baseline.
double dot_product_seq(const std::vector<double>& a,
                       const std::vector<double>& b);

// ============================================================================
// TV2 (dot_product_omp.cpp): OpenMP parallel implementations
// ============================================================================

double dot_product_omp(const std::vector<double>& a,
                       const std::vector<double>& b,
                       int num_threads,
                       DotMethod method,
                       OmpSched sched = OmpSched::STATIC,
                       int chunk = 4096);

}  // namespace ttss

#endif  // TTSS_DOT_PRODUCT_HPP
