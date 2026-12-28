#pragma once
#include "ftlq/types.hpp"

#include <atomic>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

namespace qsim {

inline std::vector<int> affinity_cpus() {
    std::vector<int> v;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) v.push_back(c);
    return v;
}

struct alignas(64) Pool {
    int n = 0;
    std::vector<std::thread> th;
    alignas(64) std::atomic<u64> gen{0};
    alignas(64) std::atomic<int> remaining{0};
    alignas(64) std::atomic<bool> stop{false};
    std::function<void(int)> job;

    Pool(int nthreads, const std::vector<int>& cpus, bool pin) : n(nthreads) {
        th.reserve(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            th.emplace_back([this, t, cpus, pin]() {
                if (pin && !cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpus[static_cast<size_t>(t) % cpus.size()], &set);
                    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                }
                u64 seen = 0;
                for (;;) {
                    u64 g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        for (int spin = 0; spin < 2000; ++spin) {
#if defined(__x86_64__)
                            __asm__ volatile("pause" ::: "memory");
#endif
                            g = gen.load(std::memory_order_acquire);
                            if (g != seen) break;
                        }
                        while ((g = gen.load(std::memory_order_acquire)) == seen) {
                            std::this_thread::yield();
                        }
                    }
                    if (stop.load(std::memory_order_acquire)) return;
                    seen = g;
                    job(t);
                    remaining.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    void run(std::function<void(int)> f) {
        job = std::move(f);
        remaining.store(n, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        while (remaining.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__)
            __asm__ volatile("pause" ::: "memory");
#endif
        }
    }

    ~Pool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        for (auto& t : th) t.join();
    }
};

} // namespace qsim
