#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

inline int longest_run(const std::vector<int>& values, int limit) {
    int current = 0;
    int best = 0;
    for (int x : values) {
        if (x > limit) {
            ++current;
            best = std::max(best, current);
        } else {
            current = 0;
        }
    }
    return best;
}

// Simple version. Removing the first element costs linear time.
// Extension: use a circular buffer and keep snapshot() in chronological order.
class History {
public:
    explicit History(std::size_t capacity) : capacity_(capacity) {}

    void add(int value) {
        if (capacity_ == 0) return;
        if (items_.size() == capacity_) {
            items_.erase(items_.begin());
        }
        items_.push_back(value);
    }

    std::vector<int> snapshot() const { return items_; }

private:
    std::size_t capacity_;
    std::vector<int> items_;
};
