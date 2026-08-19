#include "moe/device_affinity.h"

namespace moe {

void AffinityTracker::record(ExpertID id, int device_id, double compute_ms) {
    Key k{id, device_id};
    auto it = ema_.find(k);
    if (it == ema_.end()) {
        ema_[k] = compute_ms;
    } else {
        it->second = alpha_ * compute_ms + (1.0 - alpha_) * it->second;
    }
}

double AffinityTracker::expected_compute_ms(ExpertID id, int device_id) const {
    auto it = ema_.find(Key{id, device_id});
    return it == ema_.end() ? -1.0 : it->second;
}

bool AffinityTracker::has(ExpertID id, int device_id) const {
    return ema_.find(Key{id, device_id}) != ema_.end();
}

int AffinityTracker::best_device(ExpertID id) const {
    int best = -1;
    double best_ms = 0.0;
    for (const auto & kv : ema_) {
        if (kv.first.id != id) continue;
        if (best < 0 || kv.second < best_ms) {
            best = kv.first.device_id;
            best_ms = kv.second;
        }
    }
    return best;
}

} // namespace moe
