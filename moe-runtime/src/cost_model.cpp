#include "moe/cost_model.h"

namespace moe {
namespace cost_model {

double transfer_ms(uint64_t bytes, double gbps, double fixed_latency_ms) {
    if (gbps <= 0.0) return 1e12;  // effectively impossible
    // bytes * 8 bits / (gbps * 1e9 bits/s) = seconds; * 1000 => ms.
    const double seconds = (static_cast<double>(bytes) * 8.0) / (gbps * 1e9);
    return fixed_latency_ms + seconds * 1000.0;
}

DeviceTimings cost_local(double queue_wait_ms, double compute_ms) {
    DeviceTimings t;
    t.queue_wait_ms = queue_wait_ms;
    t.compute_ms = compute_ms;
    return t;
}

DeviceTimings cost_move(uint64_t weight_bytes, double observed_gbps,
                        double fixed_latency_ms, double dst_queue_ms,
                        double dst_compute_ms) {
    DeviceTimings t;
    t.transfer_ms = transfer_ms(weight_bytes, observed_gbps, fixed_latency_ms);
    t.queue_wait_ms = dst_queue_ms;
    t.compute_ms = dst_compute_ms;
    return t;
}

bool prefer_move(const DeviceTimings & local, const DeviceTimings & moved) {
    return moved.total_ms() < local.total_ms();
}

} // namespace cost_model
} // namespace moe
