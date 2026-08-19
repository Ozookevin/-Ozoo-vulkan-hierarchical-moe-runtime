#pragma once

#include "moe/expert_id.h"

#include <map>

namespace moe {

// Per-expert/per-device execution-time statistics via exponential moving
// average (blueprint section 29). Used by the scheduler to pick the cheapest
// device for a resident expert.
class AffinityTracker {
public:
    AffinityTracker() = default;
    explicit AffinityTracker(double alpha) : alpha_(alpha) {}

    void record(ExpertID id, int device_id, double compute_ms);

    // EMA of compute time; returns -1 if no observation for (id, device).
    double expected_compute_ms(ExpertID id, int device_id) const;

    bool has(ExpertID id, int device_id) const;

    // Best-known device for an expert (lowest EMA), or -1 if none.
    int best_device(ExpertID id) const;

    size_t size() const { return ema_.size(); }
    void clear() { ema_.clear(); }

private:
    struct Key {
        ExpertID id;
        int device_id = 0;
        bool operator<(const Key & o) const {
            if (id != o.id) return id < o.id;
            return device_id < o.device_id;
        }
    };

    std::map<Key, double> ema_;
    double alpha_ = 0.3;  // EMA smoothing factor
};

} // namespace moe
