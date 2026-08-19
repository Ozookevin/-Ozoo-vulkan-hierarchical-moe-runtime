#pragma once

#include <cstdint>

namespace moe {

// Timing estimate for a single device operation (blueprint sections 16, 31, 40).
struct DeviceTimings {
    double queue_wait_ms = 0.0;
    double transfer_ms  = 0.0;
    double compute_ms   = 0.0;

    double total_ms() const { return queue_wait_ms + transfer_ms + compute_ms; }
};

// Pure, backend-independent cost math. All figures are milliseconds.
namespace cost_model {

// transfer_ms = fixed_latency + bytes / observed_bandwidth (blueprint 30).
//   bytes: payload size
//   gbps:  observed bandwidth in gigabits/second
//   fixed_latency_ms: per-transfer overhead
double transfer_ms(uint64_t bytes, double gbps, double fixed_latency_ms);

// Cost to execute an expert where it already resides.
DeviceTimings cost_local(double queue_wait_ms, double compute_ms);

// Cost to move `weight_bytes` to another device and execute there.
DeviceTimings cost_move(uint64_t weight_bytes, double observed_gbps,
                        double fixed_latency_ms, double dst_queue_ms,
                        double dst_compute_ms);

// True if moving (and executing remotely) is cheaper than executing in place.
bool prefer_move(const DeviceTimings & local, const DeviceTimings & moved);

} // namespace cost_model

} // namespace moe
