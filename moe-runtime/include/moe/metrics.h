#pragma once

#include <cstdint>

namespace moe {

// Counter set for the MoE runtime (blueprint section 52). Not thread-safe by
// design: version 1 targets a single request / single sequence.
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
    void reset() { m_.reset(); }
    const MoEMetrics & snapshot() const { return m_; }

    void record_gpu_hit() { ++m_.gpu_hits; }
    void record_ram_hit() { ++m_.ram_hits; }
    void record_storage_miss() { ++m_.storage_misses; }
    void record_prefetch_requested() { ++m_.prefetch_requested; }
    void record_prefetch_useful() { ++m_.prefetch_useful; }
    void record_prefetch_wasted() { ++m_.prefetch_wasted; }
    void record_prefetch_cancelled() { ++m_.prefetch_cancelled; }
    void record_eviction() { ++m_.evictions; }
    void record_reload() { ++m_.reloads; }
    void record_thrash() { ++m_.thrash_events; }

    void add_bytes_storage_read(uint64_t b) { m_.bytes_storage_read += b; }
    void add_bytes_host_to_gpu(uint64_t b) { m_.bytes_host_to_gpu += b; }
    void add_bytes_gpu_to_host(uint64_t b) { m_.bytes_gpu_to_host += b; }
    void add_bytes_gpu_to_gpu(uint64_t b) { m_.bytes_gpu_to_gpu += b; }

    void add_storage_wait_ms(double v) { m_.storage_wait_ms += v; }
    void add_transfer_wait_ms(double v) { m_.transfer_wait_ms += v; }
    void add_queue_wait_ms(double v) { m_.queue_wait_ms += v; }
    void add_compute_ms(double v) { m_.compute_ms += v; }

private:
    MoEMetrics m_;
};

} // namespace moe
