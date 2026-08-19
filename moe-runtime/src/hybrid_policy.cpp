#include "moe/hybrid_policy.h"

#include <limits>

namespace moe {

HybridPolicy::HybridPolicy(double recency_weight, double frequency_weight)
    : recency_weight_(recency_weight), frequency_weight_(frequency_weight) {}

void HybridPolicy::on_admit(const ExpertID & id, uint64_t token) {
    auto & s = stats_[id];
    s.access_count = 1;
    s.last_token = token;
    if (token > current_token_) current_token_ = token;
}

void HybridPolicy::on_access(const ExpertID & id, uint64_t token) {
    auto & s = stats_[id];
    s.access_count += 1;
    s.last_token = token;
    if (token > current_token_) current_token_ = token;
}

void HybridPolicy::on_evict(const ExpertID & id) { stats_.erase(id); }

std::optional<ExpertID> HybridPolicy::choose_eviction(const std::vector<CacheEntryView> & candidates) {
    if (candidates.empty()) return std::nullopt;

    const CacheEntryView * worst = &candidates[0];
    double worst_score = std::numeric_limits<double>::infinity();

    for (const auto & c : candidates) {
        auto it = stats_.find(c.id);
        uint64_t count = (it != stats_.end()) ? it->second.access_count : c.access_count;
        uint64_t last  = (it != stats_.end()) ? it->second.last_token : c.last_access_token;

        const double age  = static_cast<double>(current_token_ - last);
        const double keep = frequency_weight_ * static_cast<double>(count)
                          - recency_weight_ * age;
        if (keep < worst_score) {
            worst_score = keep;
            worst = &c;
        }
    }
    return worst->id;
}

} // namespace moe
