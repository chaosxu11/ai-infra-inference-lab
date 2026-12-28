#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// Single-owner-thread teaching pool. A lease can outlive the PagePool wrapper.
class PagePool {
    struct State {
        std::vector<std::size_t> free;
        explicit State(std::size_t capacity) {
            free.reserve(capacity);  // Returning a page cannot allocate in reset().
            for (auto i = capacity; i > 0; --i) free.push_back(i - 1);
        }
    };
    std::shared_ptr<State> state_;

public:
    class Lease {
        friend class PagePool;
        std::shared_ptr<State> owner_;
        std::vector<std::size_t> pages_;

        Lease(std::shared_ptr<State> owner, std::size_t n) : owner_(std::move(owner)) {
            pages_.reserve(n);  // The only allocation happens before mutating free.
            while (n > 0) {
                pages_.push_back(owner_->free.back());
                owner_->free.pop_back();
                --n;
            }
        }

    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&&) noexcept = default;  // moved-from shared_ptr becomes empty
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                reset();
                owner_ = std::move(other.owner_);
                pages_ = std::move(other.pages_);
            }
            return *this;
        }
        ~Lease() { reset(); }

        const std::vector<std::size_t>& pages() const noexcept { return pages_; }
        void reset() noexcept {
            if (!owner_) return;
            for (auto id : pages_) owner_->free.push_back(id);
            pages_.clear();
            owner_.reset();
        }
    };

    explicit PagePool(std::size_t capacity) : state_(std::make_shared<State>(capacity)) {}
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;
    std::size_t available() const noexcept { return state_->free.size(); }

    std::optional<Lease> acquire(std::size_t n) {
        if (!n || n > available()) return std::nullopt;
        return Lease(state_, n);
    }
};

// Multi-producer, multi-consumer FIFO. The caller joins workers before destruction.
class BoundedQueue {
    const std::size_t capacity_;
    std::deque<int> data_;
    std::mutex mu_;
    std::condition_variable readable_, writable_;
    bool closed_ = false;

public:
    using Timeout = std::chrono::milliseconds;
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {
        if (!capacity_) throw std::invalid_argument("capacity is zero");
    }

    bool push(int item, Timeout timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!writable_.wait_for(lock, timeout, [&] {
                return closed_ || data_.size() < capacity_;
            }) || closed_) return false;
        data_.push_back(item);
        lock.unlock();
        readable_.notify_one();
        return true;
    }

    std::optional<int> pop(Timeout timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!readable_.wait_for(lock, timeout, [&] {
                return closed_ || !data_.empty();
            }) || data_.empty()) return std::nullopt;
        auto item = data_.front();
        data_.pop_front();
        lock.unlock();
        writable_.notify_one();
        return item;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
        }
        readable_.notify_all();
        writable_.notify_all();
    }
};
