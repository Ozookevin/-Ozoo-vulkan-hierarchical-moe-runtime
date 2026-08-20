#pragma once

#include "moe/cache_policy.h"
#include "moe/expert_id.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace moe {

// Host-RAM expert cache (blueprint section 17). Pure bookkeeping in this first
// pass: residency + capacity accounting, with eviction delegated to a CachePolicy
// (LRU by default). The actual mmap / madvise backing is added in a later phase.
class HostExpertCache {
public:
    explicit HostExpertCache(uint64_t capacity_bytes,
                             std::unique_ptr<CachePolicy> policy = nullptr);

    bool contains(ExpertID id) const;
    uint64_t resident_bytes(ExpertID id) const;  // 0 if absent

    // Admit an expert of `bytes`. If it does not fit, evicts via policy until it
    // does (or refuses if the expert alone exceeds capacity). Returns true on
    // admit; touching an already-resident expert records a hit.
    bool admit(ExpertID id, uint64_t bytes, uint64_t token = 0,
               std::vector<ExpertID> * evicted = nullptr);

    void touch(ExpertID id, uint64_t token);     // record a hit
    void evict(ExpertID id);

    uint64_t capacity() const { return capacity_bytes_; }
    uint64_t used() const { return used_bytes_; }
    size_t   resident_count() const { return resident_.size(); }

    // Current residents (unordered) — for tests and diagnostics.
    std::vector<ExpertID> residents() const;

private:
    uint64_t capacity_bytes_;
    uint64_t used_bytes_ = 0;
    std::map<ExpertID, uint64_t> resident_;   // id -> bytes
    std::unique_ptr<CachePolicy> policy_;
};

} // namespace moe
