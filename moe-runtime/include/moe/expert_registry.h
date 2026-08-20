#pragma once

#include "moe/expert_id.h"
#include "moe/expert_metadata.h"
#include "moe/tensor_names.h"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

namespace moe {

// Authoritative source of expert identity + metadata + residency (Phase 3).
// Populated from a vector of ExpertTensorDescriptor; queried by the scheduler,
// cache, and transfer manager. Residency bookkeeping is intentionally kept in
// the registry so a single structure is the source of truth for where experts
// live and what state they are in.
class ExpertRegistry {
public:
    ExpertRegistry() = default;

    void clear();

    // Add one expert tensor. A routed expert is several tensors (gate/up/down);
    // repeated ids merge their bytes into the same ExpertMetadata and append to
    // the constituent-parts list. Returns the (layer, expert) added.
    ExpertID add_expert(const ExpertTensorDescriptor & desc);

    // Bulk-add. Returns the number of distinct ExpertID entries added.
    size_t add_experts(const std::vector<ExpertTensorDescriptor> & descs);

    // Queries. get()/get_mutable() throw std::out_of_range when absent.
    bool contains(ExpertID id) const;
    const ExpertMetadata & get(ExpertID id) const;
    ExpertMetadata & get_mutable(ExpertID id);

    // Experts of one layer, ordered by expert index.
    std::vector<const ExpertMetadata *> layer(uint32_t layer) const;

    uint32_t expert_count(uint32_t layer) const;  // distinct experts in layer
    uint32_t layer_count() const;                 // distinct layers seen
    size_t   total_experts() const;
    const std::vector<ExpertMetadata> & all() const { return experts_; }

    // Residency bookkeeping used by cache/scheduler.
    void record_access(ExpertID id, uint64_t token);
    void set_state(ExpertID id, ExpertState s);
    void set_pinned(ExpertID id, bool pinned);
    void add_resident_location(ExpertID id, MemoryLocation loc);
    void remove_resident_location(ExpertID id, MemoryLocation::Type type, int device_id);

private:
    size_t index_of(ExpertID id) const;  // throws if absent

    std::vector<ExpertMetadata> experts_;
    std::map<ExpertID, size_t> index_;                // id -> slot in experts_
    std::map<uint32_t, std::vector<size_t>> layers_;  // layer -> slots (sorted by expert)
};

} // namespace moe
