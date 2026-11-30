#ifndef TTSS_COMMON_TIMER_STATS_HPP
#define TTSS_COMMON_TIMER_STATS_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttss {

// High-resolution monotonic wall-clock timer (milliseconds).
class Timer {
public:
    using Clock = std::chrono::steady_clock;

    Timer() : start_(Clock::now()) {}

    void reset() { start_ = Clock::now(); }

    double elapsed_ms() const {
        const auto now = Clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    Clock::time_point start_;
};

// Prevents the compiler from optimizing away benchmark results under -O3.
template <typename T>
inline void do_not_optimize(const T& value) {
    volatile T sink = value;
    (void)sink;
}

struct StatsSummary {
    size_t runs = 0;
    double median = 0.0;
    double mean = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
    double q1 = 0.0;
    double q3 = 0.0;
    double iqr = 0.0;
    double stddev = 0.0;
};

// Linear interpolation percentile matching NumPy/Pandas default ("linear").
inline double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted.front();
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline StatsSummary compute_stats(std::vector<double> samples) {
    StatsSummary s;
    s.runs = samples.size();
    if (samples.empty()) {
        return s;
    }

    std::sort(samples.begin(), samples.end());
    s.min_val = samples.front();
    s.max_val = samples.back();
    s.q1 = percentile_sorted(samples, 0.25);
    s.median = percentile_sorted(samples, 0.50);
    s.q3 = percentile_sorted(samples, 0.75);
    s.iqr = s.q3 - s.q1;

    double sum = 0.0;
    for (double v : samples) {
        sum += v;
    }
    s.mean = sum / static_cast<double>(s.runs);

    if (s.runs > 1) {
        double sq_diff = 0.0;
        for (double v : samples) {
            const double diff = v - s.mean;
            sq_diff += diff * diff;
        }
        s.stddev = std::sqrt(sq_diff / static_cast<double>(s.runs - 1));
    } else {
        s.stddev = 0.0;
    }

    return s;
}

inline std::string fmt_double(double value, int precision = 6) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

// Lightweight CSV writer with consistent formatting.
class CsvWriter {
public:
    explicit CsvWriter(const std::string& path) : out_(path) {
        if (!out_.is_open()) {
            throw std::runtime_error("Cannot open CSV file for writing: " + path);
        }
    }

    void write_row(const std::vector<std::string>& fields) {
        for (size_t i = 0; i < fields.size(); ++i) {
            if (i > 0) {
                out_ << ',';
            }
            out_ << fields[i];
        }
        out_ << '\n';
    }

    void flush() { out_.flush(); }

private:
    std::ofstream out_;
};

}  // namespace ttss

#endif  // TTSS_COMMON_TIMER_STATS_HPP
