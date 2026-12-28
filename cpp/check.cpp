#ifdef REFERENCE
#include "reference.hpp"
#else
#include "practice.hpp"
#endif

#include <algorithm>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace std::chrono_literals;
static_assert(!std::is_copy_constructible_v<PagePool::Lease>);
static_assert(!std::is_copy_assignable_v<PagePool::Lease>);
static_assert(std::is_nothrow_move_constructible_v<PagePool::Lease>);
static_assert(std::is_nothrow_move_assignable_v<PagePool::Lease>);

static int checks = 0;
static void expect(bool ok, const char* name) {
    ++checks;
    if (!ok) throw std::runtime_error(name);
}

static void pool_tests() {
    PagePool zero(0);
    expect(!zero.acquire(1), "zero pool");
    PagePool pool(4);
    expect(pool.available() == 4 && !pool.acquire(0), "initial capacity and zero request");
    auto a = pool.acquire(3);
    expect(a && a->pages().size() == 3, "three pages");
    auto b = pool.acquire(2);
    expect(!b && pool.available() == 1, "atomic rejection");
    b = pool.acquire(1);
    expect(b && b->pages().size() == 1, "last page");
    auto ids = std::set<std::size_t>(a->pages().begin(), a->pages().end());
    ids.insert(b->pages().front());
    expect(ids == std::set<std::size_t>({0, 1, 2, 3}), "no aliasing across leases");
    *a = std::move(*b);
    expect(pool.available() == 3 && a->pages().size() == 1, "release before move assignment");
    b->reset();
    expect(pool.available() == 3, "moved-from has no ownership");
    a->reset();
    a->reset();
    expect(pool.available() == 4, "idempotent reset");
    try {
        auto x = pool.acquire(4);
        if (!x || pool.available()) throw std::runtime_error("acquire before exception");
        throw 42;
    } catch (int) {}
    expect(pool.available() == 4, "exception unwinding");
    std::optional<PagePool::Lease> survivor;
    {
        PagePool shorter(2);
        survivor = shorter.acquire(2);
    }
    expect(survivor && survivor->pages().size() == 2, "owner lifetime");
    survivor.reset();
    for (int i = 0; i < 1000; ++i) {
        auto x = pool.acquire(4);
        if (!x || pool.available()) throw std::runtime_error("recycle");
    }
    expect(pool.available() == 4, "recycle 1000 times");
}

static void queue_tests() {
    bool rejected = false;
    try { BoundedQueue bad(0); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "zero capacity");
    BoundedQueue q(2);
    expect(!q.pop(0ms), "empty queue times out");
    expect(q.push(7, 0ms) && q.push(8, 0ms), "fill");
    expect(!q.push(9, 1ms), "bounded wait");
    std::promise<void> ready;
    auto writer = std::async(std::launch::async, [&] {
        ready.set_value();
        return q.push(10, 3000ms);
    });
    ready.get_future().wait();
    q.close();
    q.close();
    expect(writer.wait_for(1000ms) == std::future_status::ready && !writer.get(),
           "closing wakes writer");
    expect(!q.push(11, 0ms), "no writes after close");
    expect(q.pop(0ms) == 7 && q.pop(0ms) == 8 && !q.pop(0ms), "drain FIFO");
    BoundedQueue empty(1);
    auto reader = std::async(std::launch::async, [&] { return empty.pop(3000ms); });
    empty.close();
    expect(reader.wait_for(1000ms) == std::future_status::ready && !reader.get(),
           "closing wakes reader");
    BoundedQueue pipe(3);
    auto producer = std::async(std::launch::async, [&] {
        for (int i = 0; i < 2000; ++i) if (!pipe.push(i, 2000ms)) return false;
        pipe.close();
        return true;
    });
    int count = 0;
    while (auto value = pipe.pop(2000ms)) {
        if (*value != count++) throw std::runtime_error("lost or reordered item");
    }
    expect(producer.get() && count == 2000, "ordered transfer and drain");

    BoundedQueue multi(5);
    auto make_reader = [&] {
        return std::async(std::launch::async, [&] {
            std::vector<int> values;
            while (auto v = multi.pop(2000ms)) values.push_back(*v);
            return values;
        });
    };
    auto left = make_reader(), right = make_reader();
    auto put = [&](int base) {
        for (int i = 0; i < 500; ++i) if (!multi.push(base + i, 2000ms)) return false;
        return true;
    };
    auto p1 = std::async(std::launch::async, put, 0);
    auto p2 = std::async(std::launch::async, put, 500);
    bool ok1 = p1.get(), ok2 = p2.get();
    multi.close();
    auto values = left.get(), rest = right.get();
    values.insert(values.end(), rest.begin(), rest.end());
    std::sort(values.begin(), values.end());
    expect(ok1 && ok2 && values.size() == 1000, "MPMC quantity");
    for (int i = 0; i < 1000; ++i)
        if (values.at(i) != i) throw std::runtime_error("MPMC duplicated or lost item");
    expect(!multi.pop(0ms), "MPMC drain");
}

int main(int argc, char** argv) {
    const std::string target = argc == 1 ? "all" : argv[1];
    if (argc > 2 || (target != "pool" && target != "queue" && target != "all")) {
        std::cerr << "usage: check [pool|queue|all]\n";
        return 2;
    }
    try {
        if (target != "queue") pool_tests();
        if (target != "pool") queue_tests();
    } catch (const std::exception& e) {
        std::cerr << "RETRY check " << checks << " " << e.what() << '\n';
        return 1;
    }
    std::cout << "PASS " << checks << " checks\n";
}
