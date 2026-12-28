// W16. CPU indexing reference for the same FP32 binary input as the device lab.
// Logical cores run sequentially. This program does not invoke device APIs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::uint32_t test = 1;
    if (*reinterpret_cast<unsigned char*>(&test) != 1) {
        std::cerr << "Little-endian host required\n";
        return 2;
    }
    if (argc != 4) {
        std::cerr << "usage: rowmax rows width logical_cores\n";
        return 2;
    }
    std::size_t rows, width, cores;
    try {
        rows = std::stoull(argv[1]);
        width = std::stoull(argv[2]);
        cores = std::stoull(argv[3]);
    } catch (const std::exception&) {
        return 2;
    }
    if (!rows || !width || !cores || cores > 65536 || rows > 67108864 / width) return 2;
    std::vector<float> x(rows * width);
    std::ifstream input("input.bin", std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(x.data()), x.size() * sizeof(float)) ||
        input.peek() != std::char_traits<char>::eof()) return 3;
    std::vector<float> output(rows);
    std::vector<unsigned> visits(rows);
    constexpr std::size_t tile = 128;
    std::array<float, tile> scratch{};
    const auto neg_inf = -std::numeric_limits<float>::infinity();
    for (std::size_t core = 0; core < cores; ++core) {
        const auto start = core * (rows / cores) + std::min(core, rows % cores);
        const auto stop = start + rows / cores + (core < rows % cores);
        for (auto r = start; r < stop; ++r) {
            float best = neg_inf;
            for (std::size_t col = 0; col < width; col += tile) {
                const auto valid = std::min(tile, width - col);
                scratch.fill(neg_inf);
                std::copy_n(x.data() + r * width + col, valid, scratch.data());
                best = std::max(best, *std::max_element(scratch.begin(), scratch.end()));
            }
            output.at(r) = best;
            ++visits.at(r);
        }
    }
    if (std::any_of(visits.begin(), visits.end(), [](unsigned n) { return n != 1; })) return 4;
    std::ofstream result("rowmax.bin", std::ios::binary);
    result.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float));
    result.close();
    return result ? 0 : 5;
}
