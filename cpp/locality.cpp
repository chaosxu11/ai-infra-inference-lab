// W14. A locality experiment; compare builds on the same host and compiler.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

using Matrix = std::vector<std::uint32_t>;
using Clock = std::chrono::steady_clock;
static volatile std::uint64_t sink;

static std::uint64_t by_row(const Matrix& a, std::size_t n) {
    std::uint64_t sum = 0;
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) sum += a[r*n + c];
    return sum;
}

static std::uint64_t by_column(const Matrix& a, std::size_t n) {
    std::uint64_t sum = 0;
    for (std::size_t c = 0; c < n; ++c)
        for (std::size_t r = 0; r < n; ++r) sum += a[r*n + c];
    return sum;
}

static double sample(const Matrix& a, std::size_t n,
                     std::uint64_t (*fn)(const Matrix&, std::size_t)) {
    auto start = Clock::now();
    sink = fn(a, n);
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

int main() {
    std::cout << "n,bytes,repeat,first,row_us,column_us,checksum\n";
    for (std::size_t n : {128, 1024, 1025, 2048}) {
        Matrix a(n * n);
        for (std::size_t i = 0; i < a.size(); ++i) a[i] = (i * 17 + 9) % 997;
        auto expected = by_row(a, n);
        if (expected != by_column(a, n)) return 1;
        for (int i = -2; i < 12; ++i) {
            double r, c;
            if (i % 2 == 0) {
                r = sample(a, n, by_row);
                if (sink != expected) return 1;
                c = sample(a, n, by_column);
            } else {
                c = sample(a, n, by_column);
                if (sink != expected) return 1;
                r = sample(a, n, by_row);
            }
            if (sink != expected) return 1;
            if (i >= 0) std::cout << n << ',' << a.size() * sizeof(a[0]) << ',' << i
                                  << ',' << (i % 2 == 0 ? "row" : "column")
                                  << ',' << r << ',' << c << ',' << expected << '\n';
        }
    }
}
