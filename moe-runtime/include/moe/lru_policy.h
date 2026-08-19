#pragma once

#include "moe/cache_policy.h"

#include <map>

namespace moe {

// Least-recently-used (blueprint section 25): evicts the expert with the
// smallest last_access_token.
class LRUPolicy : public CachePolicy {
public:
    const char * name() const override { return "lru"; }

    void on_admit(const ExpertID & id, uint64_t token) override;
    void on_access(const ExpertID & id, uint64_t token) override;
    void on_evict(const ExpertID & id) override;

    std::optional<ExpertID> choose_eviction(
        const std::vector<CacheEntryView> & candidates) override;

    // For tests/diagnostics: last recorded token for an id, or 0 if absent.
    uint64_t last_token(const ExpertID & id) const;

private:
    std::map<ExpertID, uint64_t> last_token_;
};

} // namespace moe
