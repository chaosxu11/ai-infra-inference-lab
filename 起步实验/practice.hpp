#pragma once
#include <cstddef>
#include <vector>

// W01. Replace the placeholder. Empty input returns 0. Compare strictly > limit.
// The list length is at most 100,000. No need for pointers or manual allocation.
inline int longest_run(const std::vector<int>& values, int limit) {
    (void)values;  // These two lines just silence warnings until you start.
    (void)limit;
    return -1;
}

// W02. Keep the last capacity values, from oldest to newest.
// A zero-capacity history accepts calls and always stays empty.
class History {
public:
    explicit History(std::size_t capacity) : capacity_(capacity) {}

    void add(int value) {
        if (capacity_ == 0) return;
        (void)value;  // Replace this line with your own code.
    }

    std::vector<int> snapshot() const { return items_; }

private:
    std::size_t capacity_;
    std::vector<int> items_;
};
