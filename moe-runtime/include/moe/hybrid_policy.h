#pragma once

#include "moe/cache_policy.h"

#include <map>

namespace moe {

// Weighted recency + frequency policy (blueprint sections 22/26). For each
// candidate it computes a keep-score:
//
//   keep_score = frequency_weight * access_count
//              - recency_weight * (current_token - last_access_token)
//
// Higher keep-score => keep; the candidate with the lowest score is evicted.
// With frequency_weight = 0 this degenerates to LRU; with recency_weight = 0 it
// degenerates to LFU.
class HybridPolicy : public CachePolicy {
public:
    explicit HybridPolicy(double recency_weight = 1.0, double frequency_weight = 1.0);

    const char * name() const override { return "hybrid"; }

    void on_admit(const ExpertID & id, uint64_t token) override;
    void on_access(const ExpertID & id, uint64_t token) override;
    void on_evict(const ExpertID & id) override;

    std::optional<ExpertID> choose_eviction(
        const std::vector<CacheEntryView> & candidates) override;

private:
    struct Stats {
        uint64_t access_count = 0;
        uint64_t last_token   = 0;
    };

    std::map<ExpertID, Stats> stats_;
    uint64_t current_token_ = 0;
    double recency_weight_;
    double frequency_weight_;
};

} // namespace moe
