#pragma once

#include "moe/cache_policy.h"

#include <map>

namespace moe {

// Least-frequently-used (blueprint section 26): evicts the expert with the
// smallest access_count; ties broken by oldest last_access_token.
class LFUPolicy : public CachePolicy {
public:
    const char * name() const override { return "lfu"; }

    void on_admit(const ExpertID & id, uint64_t token) override;
    void on_access(const ExpertID & id, uint64_t token) override;
    void on_evict(const ExpertID & id) override;

    std::optional<ExpertID> choose_eviction(
        const std::vector<CacheEntryView> & candidates) override;

    // For tests/diagnostics: recorded access count, or 0 if absent.
    uint64_t access_count(const ExpertID & id) const;

private:
    std::map<ExpertID, uint64_t> count_;
    std::map<ExpertID, uint64_t> last_token_;
};

} // namespace moe
