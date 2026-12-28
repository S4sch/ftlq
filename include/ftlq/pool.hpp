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

inline std::vector<int> parse_node_cpulist(int node) {
    std::vector<int> out;
    char path[128];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", node);
    FILE* f = std::fopen(path, "r");
    if (!f) return out;
    char buf[512];
    if (std::fgets(buf, sizeof buf, f)) {
        const char* p = buf;
        while (*p && *p != '\n') {
            int a = 0, b = 0;
            char* e = nullptr;
            a = int(std::strtol(p, &e, 10));
            b = a;
            if (*e == '-') b = int(std::strtol(e + 1, &e, 10));
            for (int c = a; c <= b; ++c) out.push_back(c);
            p = (*e == ',') ? (e + 1) : e;
        }
    }
    std::fclose(f);
    return out;
}

// Returns [Socket 0 CPUs ... | Socket 1 CPUs ...] (balanced pairs for --numa-split!)
inline std::vector<int> dual_socket_cpus() {
    auto n0 = parse_node_cpulist(0);
    auto n1 = parse_node_cpulist(1);
    if (n0.empty() || n1.empty()) return affinity_cpus();
    size_t half = std::min(n0.size(), n1.size());
    std::vector<int> out;
    out.reserve(2 * half);
    for (size_t i = 0; i < half; ++i) out.push_back(n0[i]);
    for (size_t i = 0; i < half; ++i) out.push_back(n1[i]);
    return out;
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
