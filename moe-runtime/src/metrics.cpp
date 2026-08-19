#include "moe/metrics.h"

namespace moe {

double MoEMetrics::prediction_precision() const {
    const uint64_t denom = prefetch_useful + prefetch_wasted;
    return denom == 0 ? 0.0
                      : static_cast<double>(prefetch_useful) / static_cast<double>(denom);
}

double MoEMetrics::prediction_recall() const {
    const uint64_t denom = prefetch_useful + storage_misses;
    return denom == 0 ? 0.0
                      : static_cast<double>(prefetch_useful) / static_cast<double>(denom);
}

void MoEMetrics::reset() {
    *this = MoEMetrics{};
}

} // namespace moe
