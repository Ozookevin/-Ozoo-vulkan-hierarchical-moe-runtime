#pragma once

#include "moe/expert_id.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace moe {

// Read-only view of a resident expert, enough for an eviction decision.
struct CacheEntryView {
    ExpertID id;
    uint64_t last_access_token = 0;
    uint64_t access_count = 0;
    double   frequency = 0.0;       // global frequency (raw count or 0..1)
    double   prediction_score = 0.0;
    bool     pinned = false;
    bool     executing = false;
    bool     transfer_in_progress = false;
    uint64_t bytes = 0;
};

// Eviction/admission policy (blueprint sections 25-26, 64). Stateful: policies
// keep their own recency/frequency tables and are fed events by the cache.
class CachePolicy {
public:
    virtual ~CachePolicy() = default;
    virtual const char * name() const = 0;

    virtual void on_admit(const ExpertID & id, uint64_t token) = 0;
    virtual void on_access(const ExpertID & id, uint64_t token) = 0;
    virtual void on_evict(const ExpertID & id) = 0;

    // Choose an eviction victim from `candidates` (already filtered to eligible
    // experts). Returns std::nullopt if nothing should be evicted.
    virtual std::optional<ExpertID> choose_eviction(
        const std::vector<CacheEntryView> & candidates) = 0;
};

} // namespace moe
