#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "rendering/Sampler.h"

namespace {
using namespace pathtracer;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Pearson correlation between x[i] and x[i + 1].
double lag_one_correlation(const std::vector<double>& values) {
    const std::size_t n = values.size() - 1;
    double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_xx = 0.0, sum_yy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = values[i];
        const double y = values[i + 1];
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_xx += x * x;
        sum_yy += y * y;
    }
    const double count = static_cast<double>(n);
    const double mean_x = sum_x / count;
    const double mean_y = sum_y / count;
    const double covariance = sum_xy / count - mean_x * mean_y;
    const double variance_x = sum_xx / count - mean_x * mean_x;
    const double variance_y = sum_yy / count - mean_y * mean_y;
    return covariance / std::sqrt(variance_x * variance_y);
}

// Output of the PCG reference demo (pcg32_srandom_r(&rng, 42, 54)). A wrong
// shift or constant still looks random; only exact values catch it.
void test_matches_pcg_reference() {
    Sampler sampler{42, 54};
    const std::uint32_t expected[] = {0xa15c02b7, 0x7b47f409, 0xba1d3330,
                                      0x83d2f293, 0xbfa4784b, 0xcbed606e};
    for (const std::uint32_t value : expected) {
        check(sampler.next_u32() == value, "PCG32 output differs from the reference");
    }
}

void test_uniform_range_mean_variance() {
    Sampler sampler{7};
    constexpr int count = 1'000'000;
    double sum = 0.0;
    double sum_squares = 0.0;
    for (int i = 0; i < count; ++i) {
        const double u = sampler.next_1d();
        check(u >= 0.0 && u < 1.0, "next_1d left [0, 1)");
        sum += u;
        sum_squares += u * u;
    }
    const double mean = sum / count;
    const double variance = sum_squares / count - mean * mean;
    check(std::abs(mean - 0.5) < 0.002, "next_1d mean is not 1/2");
    check(std::abs(variance - 1.0 / 12.0) < 0.002, "next_1d variance is not 1/12");
}

void test_for_sample_is_a_pure_function() {
    Sampler a = Sampler::for_sample(42, 1000, 3);
    Sampler b = Sampler::for_sample(42, 1000, 3);
    for (int i = 0; i < 8; ++i) {
        check(a.next_u32() == b.next_u32(), "same arguments must give the same sequence");
    }

    const std::uint32_t base = Sampler::for_sample(42, 1000, 3).next_u32();
    check(Sampler::for_sample(42, 1001, 3).next_u32() != base, "pixel must change the sequence");
    check(Sampler::for_sample(42, 1000, 4).next_u32() != base, "sample must change the sequence");
    check(Sampler::for_sample(43, 1000, 3).next_u32() != base, "seed must change the sequence");
}

void test_neighbouring_sequences_are_independent() {
    constexpr std::uint32_t count = 100'000;
    std::vector<double> by_pixel;
    std::vector<double> by_sample;
    by_pixel.reserve(count);
    by_sample.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        by_pixel.push_back(Sampler::for_sample(42, i, 0).next_1d());
        by_sample.push_back(Sampler::for_sample(42, 5, i).next_1d());
    }
    // Standard error is about 1/sqrt(count) = 0.003, so 0.02 is ~6 sigma.
    check(std::abs(lag_one_correlation(by_pixel)) < 0.02,
          "neighbouring pixels have correlated random numbers");
    check(std::abs(lag_one_correlation(by_sample)) < 0.02,
          "neighbouring samples have correlated random numbers");
}

}  // namespace

int main() {
    try {
        test_matches_pcg_reference();
        test_uniform_range_mean_variance();
        test_for_sample_is_a_pure_function();
        test_neighbouring_sequences_are_independent();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
