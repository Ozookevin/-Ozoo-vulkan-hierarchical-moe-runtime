#include "moe/router_history.h"

namespace moe {

RouterHistory::RouterHistory(size_t capacity) : capacity_(capacity ? capacity : 1) {}

void RouterHistory::record(const RouterEvent & e) {
    ring_.push_back(e);
    while (ring_.size() > capacity_) ring_.pop_front();
}

std::vector<RouterEvent> RouterHistory::recent(size_t n) const {
    std::vector<RouterEvent> out;
    if (ring_.empty()) return out;
    size_t start = (n >= ring_.size()) ? 0 : ring_.size() - n;
    for (size_t i = start; i < ring_.size(); ++i) out.push_back(ring_[i]);
    return out;
}

std::optional<RouterEvent> RouterHistory::most_recent(uint32_t layer) const {
    for (auto it = ring_.rbegin(); it != ring_.rend(); ++it) {
        if (it->layer == layer) return *it;
    }
    return std::nullopt;
}

} // namespace moe
