#include "kmeans.hpp"
#include "../common/timer_stats.hpp"

#include <cctype>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttss {

namespace {

bool is_blank_line(const std::string& line) {
    for (unsigned char ch : line) {
        if (!std::isspace(ch)) {
            return false;
        }
    }
    return true;
}

bool try_parse_csv_row(const std::string& line, std::vector<double>& out_row) {
    out_row.clear();
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        // Loai bo khoang trang dau/cuoi cell
        size_t start = 0;
        while (start < cell.size() &&
               std::isspace(static_cast<unsigned char>(cell[start]))) {
            ++start;
        }
        size_t end = cell.size();
        while (end > start &&
               std::isspace(static_cast<unsigned char>(cell[end - 1]))) {
            --end;
        }
        if (start == end) {
            return false;
        }
        try {
            size_t pos = 0;
            const std::string trimmed = cell.substr(start, end - start);
            const double val = std::stod(trimmed, &pos);
            if (pos != trimmed.size()) {
                return false;
            }
            out_row.push_back(val);
        } catch (const std::exception&) {
            return false;
        }
    }
    return !out_row.empty();
}

}  // namespace

Dataset generate_gaussian_blobs(size_t n,
                                size_t d,
                                int k,
                                uint64_t seed,
                                double cluster_std,
                                double center_box) {
    if (d == 0) {
        throw std::invalid_argument("generate_gaussian_blobs: dimension d must be > 0");
    }
    if (k <= 0) {
        throw std::invalid_argument("generate_gaussian_blobs: number of clusters k must be > 0");
    }
    if (cluster_std < 0.0) {
        throw std::invalid_argument("generate_gaussian_blobs: cluster_std must be >= 0");
    }

    Dataset ds;
    ds.n = n;
    ds.d = d;
    ds.data.resize(n * d);

    if (n == 0) {
        return ds;
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> center_dist(-center_box, center_box);
    std::normal_distribution<double> noise_dist(0.0, cluster_std);

    const size_t num_clusters = static_cast<size_t>(k);
    std::vector<double> true_centers(num_clusters * d);
    for (size_t c = 0; c < num_clusters * d; ++c) {
        true_centers[c] = center_dist(rng);
    }

    // Phan bo deu diem vao k cum va tron ngau nhien thu tu cum
    std::uniform_int_distribution<size_t> cluster_pick(0, num_clusters - 1);
    for (size_t i = 0; i < n; ++i) {
        const size_t c = (i < num_clusters) ? i : cluster_pick(rng);
        const size_t base_point = i * d;
        const size_t base_center = c * d;
        for (size_t j = 0; j < d; ++j) {
            ds.data[base_point + j] = true_centers[base_center + j] + noise_dist(rng);
        }
    }

    return ds;
}

Dataset load_dataset_csv(const std::string& filepath, double* io_ms) {
    Timer timer;

    std::ifstream fin(filepath);
    if (!fin.is_open()) {
        throw std::runtime_error("load_dataset_csv: cannot open file: " + filepath);
    }

    Dataset ds;
    std::string line;
    std::vector<double> row;
    bool first_non_empty = true;
    size_t line_no = 0;

    while (std::getline(fin, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (is_blank_line(line)) {
            continue;
        }

        if (!try_parse_csv_row(line, row)) {
            if (first_non_empty) {
                // Cho phep bo qua dong tieu de (header) o dong dau tien
                first_non_empty = false;
                continue;
            }
            throw std::runtime_error("load_dataset_csv: invalid numeric data at line " +
                                     std::to_string(line_no));
        }

        first_non_empty = false;
        if (ds.d == 0) {
            ds.d = row.size();
        } else if (row.size() != ds.d) {
            throw std::runtime_error("load_dataset_csv: inconsistent column count at line " +
                                     std::to_string(line_no));
        }

        ds.data.insert(ds.data.end(), row.begin(), row.end());
        ++ds.n;
    }

    if (io_ms != nullptr) {
        *io_ms = timer.elapsed_ms();
    }

    return ds;
}

}  // namespace ttss