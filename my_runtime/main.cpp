// W01: your request replayer. See docs/01-工程训练.md.
// Build and check from the repository root with: python cpp_lab.py replay
#include <charconv>
#include <iostream>
#include <string_view>
#include <vector>

// Call once per turn. Use -1 if this turn accepts no candidate. ID 0 is valid.
void emit(int turn, int positions, int kv, int generated, int accepted, bool finished) {
    std::cout << turn << ' ' << positions << ' ' << kv << ' ' << generated << ' '
              << accepted << ' ' << static_cast<int>(finished) << '\n';
}

void replay(int prompt, int outputs, int chunk, const std::vector<int>& candidates) {
    // TODO: design your request state and advance it one turn at a time.
    // candidates.at(0) is the result of the first forward, even for a partial prefill.
    // Write diagnostics to std::cerr. Only emit(...) belongs on stdout.
    std::cerr << "TODO replay: prompt=" << prompt << " outputs=" << outputs
              << " chunk=" << chunk << " first_candidate=" << candidates.at(0) << '\n';
}

int parse_length(std::string_view text) {
    int value = 0;
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end ? value : 0;
}

int main(int argc, char** argv) {
    if (argc != 1 && argc != 4) {
        std::cerr << "usage: replay [prompt outputs chunk]\n";
        return 2;
    }
    const int prompt = argc == 4 ? parse_length(argv[1]) : 5;
    const int outputs = argc == 4 ? parse_length(argv[2]) : 3;
    const int chunk = argc == 4 ? parse_length(argv[3]) : 3;
    if (prompt < 1 || prompt > 64 || outputs < 1 || outputs > 16 || chunk < 1 || chunk > 64) {
        std::cerr << "prompt and chunk must be 1..64, outputs must be 1..16\n";
        return 2;
    }

    // Fixed synthetic model results, starting with 47, 0, 17, 34, ...
    std::vector<int> candidates;
    for (int i = 0; i < prompt + outputs; ++i) {
        candidates.push_back((47 + 17 * i) % 64);
    }
    replay(prompt, outputs, chunk, candidates);
}
