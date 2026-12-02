#include "../src/dot_product/dot_product.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void expect_near(const std::string& name,
                 double actual,
                 double expected,
                 double tol = 1e-9) {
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

void test_edge_cases() {
    const std::vector<double> empty_a, empty_b;
    expect_near("empty_seq", ttss::dot_product_seq(empty_a, empty_b), 0.0);
    expect_near("empty_omp_reduction",
                ttss::dot_product_omp(empty_a, empty_b, 4, ttss::DotMethod::OMP_REDUCTION), 0.0);

    const std::vector<double> one_a = {3.5};
    const std::vector<double> one_b = {-2.0};
    expect_near("single_seq", ttss::dot_product_seq(one_a, one_b), -7.0);
    expect_near("single_omp_local_padded",
                ttss::dot_product_omp(one_a, one_b, 4, ttss::DotMethod::OMP_LOCAL_PADDED), -7.0);

    const std::vector<double> ones_a(100000, 1.0);
    const std::vector<double> ones_b(100000, 1.0);
    expect_near("ones_1e5_seq", ttss::dot_product_seq(ones_a, ones_b), 100000.0);
    expect_near("ones_1e5_omp_reduction",
                ttss::dot_product_omp(ones_a, ones_b, 4, ttss::DotMethod::OMP_REDUCTION), 100000.0);
    expect_near("ones_1e5_omp_local_padded",
                ttss::dot_product_omp(ones_a, ones_b, 4, ttss::DotMethod::OMP_LOCAL_PADDED), 100000.0);
    expect_near("ones_1e5_omp_atomic",
                ttss::dot_product_omp(ones_a, ones_b, 4, ttss::DotMethod::OMP_ATOMIC), 100000.0);

    const std::vector<double> ortho_a = {1.0, -2.0, 3.0, -4.0, 2.0, -1.0};
    const std::vector<double> ortho_b = {2.0,  1.0, 4.0,  3.0, 1.0,  2.0};
    expect_near("orthogonal_seq", ttss::dot_product_seq(ortho_a, ortho_b), 0.0);
    expect_near("orthogonal_omp_reduction",
                ttss::dot_product_omp(ortho_a, ortho_b, 4, ttss::DotMethod::OMP_REDUCTION), 0.0);
}

void test_sample_csv() {
    std::vector<double> a, b;
    if (!ttss::load_vectors_csv("data/sample_dot.csv", a, b)) {
        std::cerr << "[FAIL] cannot load data/sample_dot.csv\n";
        ++g_failed;
        return;
    }

    const double expected = -1.0;
    expect_near("sample_csv_seq", ttss::dot_product_seq(a, b), expected);
    expect_near("sample_csv_omp_reduction",
                ttss::dot_product_omp(a, b, 4, ttss::DotMethod::OMP_REDUCTION), expected);
    expect_near("sample_csv_omp_local_padded",
                ttss::dot_product_omp(a, b, 4, ttss::DotMethod::OMP_LOCAL_PADDED), expected);
    expect_near("sample_csv_omp_atomic",
                ttss::dot_product_omp(a, b, 4, ttss::DotMethod::OMP_ATOMIC), expected);
}

void test_all_omp_variants_vs_seq() {
    std::vector<double> a, b;
    ttss::generate_vectors(a, b, 200000, 42);
    const double seq_ref = ttss::dot_product_seq(a, b);

    const std::vector<int> thread_counts = {1, 2, 4, 8, 16};
    const std::vector<ttss::DotMethod> methods = {
        ttss::DotMethod::OMP_REDUCTION,
        ttss::DotMethod::OMP_LOCAL_PADDED,
        ttss::DotMethod::OMP_ATOMIC
    };
    const std::vector<ttss::OmpSched> scheds = {
        ttss::OmpSched::STATIC,
        ttss::OmpSched::DYNAMIC,
        ttss::OmpSched::GUIDED
    };

    for (ttss::DotMethod m : methods) {
        for (ttss::OmpSched sc : scheds) {
            for (int t : thread_counts) {
                const double val = ttss::dot_product_omp(a, b, t, m, sc, 1024);
                const std::string label =
                    "vs_seq_" + ttss::to_string(m) + "_" + ttss::to_string(sc) + "_t" + std::to_string(t);
                expect_near(label, val, seq_ref, 1e-9);
            }
        }
    }
}

}  // namespace

int main() {
    test_edge_cases();
    test_sample_csv();
    test_all_omp_variants_vs_seq();

    if (g_failed == 0) {
        std::cout << "\nALL DOT PRODUCT TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\nDOT PRODUCT TESTS FAILED: " << g_failed << " failure(s).\n";
    return 1;
}