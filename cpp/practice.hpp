#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

// W09–13. Implement the API without changing check.cpp. Work in a single thread.
// A Lease must own the allocation and remain valid if the pool wrapper dies.
class PagePool {
public:
    class Lease {
    public:
        Lease() = default;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&&) noexcept = default;            // TODO: inspect move assignment
        Lease& operator=(Lease&&) noexcept = default;
        const std::vector<std::size_t>& pages() const noexcept { return pages_; }
        void reset() noexcept { /* TODO: return every owned page once */ }
    private:
        friend class PagePool;
        std::vector<std::size_t> pages_;
    };

    explicit PagePool(std::size_t capacity) { (void)capacity; }
    std::size_t available() const noexcept { return 0; }
    std::optional<Lease> acquire(std::size_t n) {
        (void)n;  // TODO: reject zero, oversize and partial allocations
        return std::nullopt;
    }
};

// W18–20. Nonzero capacity. Close wakes all waiters, drains queued data,
// and rejects further writes. Each call has a finite timeout.
class BoundedQueue {
public:
    using Timeout = std::chrono::milliseconds;
    explicit BoundedQueue(std::size_t capacity) { (void)capacity; }
    bool push(int item, Timeout timeout) {
        (void)item;
        (void)timeout;
        return false;
    }
    std::optional<int> pop(Timeout timeout) {
        (void)timeout;
        return std::nullopt;
    }
    void close() {}
};
