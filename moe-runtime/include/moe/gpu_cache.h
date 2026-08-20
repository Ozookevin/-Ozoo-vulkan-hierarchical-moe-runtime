#pragma once

#include "moe/cache_policy.h"
#include "moe/expert_id.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace moe {

struct GPUSlot {
    uint32_t slot = 0;
    ExpertID expert{};
    uint64_t bytes = 0;
    uint64_t last_access_token = 0;
    bool occupied = false;
    bool pinned = false;
    bool executing = false;
};

// Persistent per-device slot map. It owns residency metadata and eviction
// decisions; backend allocation/upload is supplied by the Vulkan integration.
class GPUExpertCache {
public:
    GPUExpertCache(uint32_t device_id, uint64_t capacity_bytes,
                   uint64_t emergency_reserve_bytes = 0,
                   std::unique_ptr<CachePolicy> policy = nullptr);

    uint32_t device_id() const { return device_id_; }
    uint64_t capacity() const { return capacity_bytes_; }
    uint64_t emergency_reserve() const { return emergency_reserve_bytes_; }
    uint64_t used() const { return used_bytes_; }
    uint64_t usable_capacity() const { return capacity_bytes_ - std::min(capacity_bytes_, emergency_reserve_bytes_); }

    bool contains(ExpertID id) const;
    const GPUSlot * find(ExpertID id) const;
    std::vector<ExpertID> residents() const;
    // Experts evicted by the most recent admit() call. The caller uses this
    // to keep the global registry's residency locations synchronized.
    const std::vector<ExpertID> & last_evicted() const { return last_evicted_; }

    // Admits metadata into a persistent slot, evicting LRU non-pinned/non-
    // executing entries. Returns the slot chosen for upload.
    std::optional<GPUSlot> admit(ExpertID id, uint64_t bytes, uint64_t token = 0,
                                 bool pinned = false, bool speculative = false);
    void touch(ExpertID id, uint64_t token);
    bool evict(ExpertID id);
    void clear();

private:
    uint32_t device_id_;
    uint64_t capacity_bytes_;
    uint64_t emergency_reserve_bytes_;
    uint64_t used_bytes_ = 0;
    uint32_t next_slot_ = 0;
    std::unique_ptr<CachePolicy> policy_;
    std::vector<GPUSlot> slots_;
    std::vector<ExpertID> last_evicted_;
};

} // namespace moe
