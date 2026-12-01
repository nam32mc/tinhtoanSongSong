#include "dot_product.hpp"

#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ttss {

void generate_vectors(std::vector<double>& a,
                      std::vector<double>& b,
                      std::size_t n,
                      std::uint64_t seed) {
    a.resize(n);
    b.resize(n);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }
}

bool load_vectors_csv(const std::string& path,
                      std::vector<double>& a,
                      std::vector<double>& b) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return false;
    }

    a.clear();
    b.clear();

    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string col1, col2;
        if (!std::getline(ss, col1, ',') || !std::getline(ss, col2, ',')) {
            if (first_line) {
                first_line = false;
                continue;
            }
            return false;
        }

        try {
            double va = std::stod(col1);
            double vb = std::stod(col2);
            a.push_back(va);
            b.push_back(vb);
        } catch (const std::exception&) {
            // Skip header line (e.g., "a,b")
            if (first_line) {
                first_line = false;
                continue;
            }
            return false;
        }
        first_line = false;
    }

    return !a.empty() && a.size() == b.size();
}

double dot_product_seq(const std::vector<double>& a,
                       const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_product_seq: vector sizes must match");
    }

    double sum = 0.0;
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

}  // namespace ttss
