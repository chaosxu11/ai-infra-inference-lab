// C++17. The normal build checks practice.hpp.
// With -DREFERENCE, the compiler checks the separate reference solution.
#ifdef REFERENCE
#include "solution/answer.hpp"
#else
#include "practice.hpp"
#endif
#include <iostream>
#include <string>
#include <vector>

static int total = 0;
static int errors = 0;

static void expect(bool ok, const char* test) {
    ++total;
    if (!ok) {
        ++errors;
        std::cout << "  FAIL  " << test << '\n';
    }
}

static void week1() {
    expect(longest_run({4, 5, 2, 6, 7, 8}, 3) == 3, "W1 end of input");
    expect(longest_run({}, 0) == 0, "W1 empty input");
    expect(longest_run({3, 3, 3}, 3) == 0, "W1 equal is not greater");
    expect(longest_run({9}, 3) == 1, "W1 one match");
    expect(longest_run({-5, -1, -2, -5}, -3) == 2, "W1 negative values");
    expect(longest_run({4, 5, 3, 7, 8}, 3) == 2, "W1 tie and reset");
    expect(longest_run({7, 6, 5, 1, 9}, 4) == 3, "W1 keep maximum");
    expect(longest_run(std::vector<int>(100000, 1), 0) == 100000, "W1 long run");
}

static void week2() {
    using List = std::vector<int>;
    History h(3);
    expect(h.snapshot().empty(), "W2 start empty");
    h.add(10);
    expect(h.snapshot() == List{10}, "W2 first item");
    h.add(20); h.add(30);
    expect(h.snapshot() == List{10,20,30}, "W2 exactly full");
    auto saved = h.snapshot();
    h.add(40);
    expect(h.snapshot() == List{20,30,40}, "W2 overwrite oldest");
    expect(saved == List{10,20,30}, "W2 snapshot independent of later writes");
    for (int x : {50,60,70,80,90,100,110}) h.add(x);
    expect(h.snapshot() == List{90,100,110}, "W2 repeated wraparound");
    History single(1);
    single.add(-3); single.add(-5);
    expect(single.snapshot() == List{-5}, "W2 capacity one");
    History zero(0);
    zero.add(42);
    expect(zero.snapshot().empty(), "W2 zero capacity stays empty");
    History copied = h;
    copied.add(120);
    expect(copied.snapshot() == List{100,110,120} &&
           h.snapshot() == List{90,100,110}, "W2 independent objects");
    History repeat(2);
    repeat.add(9); repeat.add(9);
    expect(repeat.snapshot() == List{9,9}, "W2 duplicates");
}

int main(int argc, char** argv) {
    const std::string arg = argc > 1 ? argv[1] : "all";
    if (argc > 2 || (arg != "1" && arg != "2" && arg != "all")) {
        std::cerr << "usage: check [1|2|all]\n";
        return 2;
    }
    if (arg != "2") week1();
    if (arg != "1") week2();
    std::cout << (errors ? "RETRY " : "PASS ") << (total-errors) << '/' << total << '\n';
    return errors ? 1 : 0;
}
