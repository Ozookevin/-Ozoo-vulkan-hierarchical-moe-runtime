#pragma once

#include <cstdint>
#include <mutex>

namespace moe {

// Counter set for the MoE runtime (blueprint section 52).
struct MoEMetrics {
    uint64_t gpu_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t storage_misses = 0;

    uint64_t prefetch_requested = 0;
    uint64_t prefetch_useful = 0;
    uint64_t prefetch_wasted = 0;
    uint64_t prefetch_cancelled = 0;

    uint64_t evictions = 0;
    uint64_t reloads = 0;
    uint64_t thrash_events = 0;

    uint64_t bytes_storage_read = 0;
    uint64_t bytes_host_to_gpu = 0;
    uint64_t bytes_gpu_to_host = 0;
    uint64_t bytes_gpu_to_gpu = 0;

    double storage_wait_ms = 0.0;
    double transfer_wait_ms = 0.0;
    double queue_wait_ms = 0.0;
    double compute_ms = 0.0;

    // useful / (useful + wasted)
    double prediction_precision() const;
    // useful / (useful + synchronous storage misses) — proxy for "blocked misses avoided"
    double prediction_recall() const;

    void reset();
};

// Thin accumulator over MoEMetrics.
class Metrics {
public:
    void reset() { std::lock_guard<std::mutex> lock(mutex_); m_.reset(); }
    MoEMetrics snapshot() const { std::lock_guard<std::mutex> lock(mutex_); return m_; }

    void record_gpu_hit() { std::lock_guard<std::mutex> lock(mutex_); ++m_.gpu_hits; }
    void record_ram_hit() { std::lock_guard<std::mutex> lock(mutex_); ++m_.ram_hits; }
    void record_storage_miss() { std::lock_guard<std::mutex> lock(mutex_); ++m_.storage_misses; }
    void record_prefetch_requested() { std::lock_guard<std::mutex> lock(mutex_); ++m_.prefetch_requested; }
    void record_prefetch_useful() { std::lock_guard<std::mutex> lock(mutex_); ++m_.prefetch_useful; }
    void record_prefetch_wasted() { std::lock_guard<std::mutex> lock(mutex_); ++m_.prefetch_wasted; }
    void record_prefetch_cancelled() { std::lock_guard<std::mutex> lock(mutex_); ++m_.prefetch_cancelled; }
    void record_eviction() { std::lock_guard<std::mutex> lock(mutex_); ++m_.evictions; }
    void record_reload() { std::lock_guard<std::mutex> lock(mutex_); ++m_.reloads; }
    void record_thrash() { std::lock_guard<std::mutex> lock(mutex_); ++m_.thrash_events; }

    void add_bytes_storage_read(uint64_t b) { std::lock_guard<std::mutex> lock(mutex_); m_.bytes_storage_read += b; }
    void add_bytes_host_to_gpu(uint64_t b) { std::lock_guard<std::mutex> lock(mutex_); m_.bytes_host_to_gpu += b; }
    void add_bytes_gpu_to_host(uint64_t b) { std::lock_guard<std::mutex> lock(mutex_); m_.bytes_gpu_to_host += b; }
    void add_bytes_gpu_to_gpu(uint64_t b) { std::lock_guard<std::mutex> lock(mutex_); m_.bytes_gpu_to_gpu += b; }

    void add_storage_wait_ms(double v) { std::lock_guard<std::mutex> lock(mutex_); m_.storage_wait_ms += v; }
    void add_transfer_wait_ms(double v) { std::lock_guard<std::mutex> lock(mutex_); m_.transfer_wait_ms += v; }
    void add_queue_wait_ms(double v) { std::lock_guard<std::mutex> lock(mutex_); m_.queue_wait_ms += v; }
    void add_compute_ms(double v) { std::lock_guard<std::mutex> lock(mutex_); m_.compute_ms += v; }

private:
    mutable std::mutex mutex_;
    MoEMetrics m_;
};

} // namespace moe
