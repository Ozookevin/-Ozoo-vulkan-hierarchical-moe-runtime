#include "moe/expert_registry.h"

#include <algorithm>
#include <utility>

namespace moe {

void ExpertRegistry::clear() {
    experts_.clear();
    index_.clear();
    layers_.clear();
}

ExpertID ExpertRegistry::add_expert(const ExpertTensorDescriptor & desc) {
    auto it = index_.find(desc.id);
    if (it != index_.end()) {
        ExpertMetadata & meta = experts_[it->second];
        ExpertTensorPart part;
        part.name = desc.tensor_name;
        part.storage_offset = desc.storage_offset;
        part.bytes = desc.bytes;
        part.ggml_type = desc.ggml_type;
        part.kind = desc.kind;
        meta.parts.push_back(std::move(part));
        meta.storage_bytes += desc.bytes;
        return desc.id;
    }

    ExpertMetadata meta;
    meta.id = desc.id;
    meta.storage_offset = desc.storage_offset;
    meta.storage_bytes  = desc.bytes;
    meta.quant.ggml_type = desc.ggml_type;
    meta.representative_tensor = desc.tensor_name;
    meta.residency_class = ResidencyClass::EXPERT_CACHEABLE;
    meta.state = ExpertState::STORAGE_ONLY;

    ExpertTensorPart part;
    part.name = desc.tensor_name;
    part.storage_offset = desc.storage_offset;
    part.bytes = desc.bytes;
    part.ggml_type = desc.ggml_type;
    part.kind = desc.kind;
    meta.parts.push_back(std::move(part));

    const size_t slot = experts_.size();
    experts_.push_back(std::move(meta));
    index_.emplace(desc.id, slot);
    layers_[desc.id.layer].push_back(slot);

    auto & v = layers_[desc.id.layer];
    std::sort(v.begin(), v.end(), [this](size_t a, size_t b) {
        return experts_[a].id.expert < experts_[b].id.expert;
    });

    return desc.id;
}

size_t ExpertRegistry::add_experts(const std::vector<ExpertTensorDescriptor> & descs) {
    const size_t before = total_experts();
    for (const auto & d : descs) add_expert(d);
    return total_experts() - before;
}

bool ExpertRegistry::contains(ExpertID id) const {
    return index_.find(id) != index_.end();
}

size_t ExpertRegistry::index_of(ExpertID id) const {
    auto it = index_.find(id);
    if (it == index_.end()) {
        throw std::out_of_range("ExpertRegistry: no such expert " +
                                std::to_string(id.layer) + "." + std::to_string(id.expert));
    }
    return it->second;
}

const ExpertMetadata & ExpertRegistry::get(ExpertID id) const {
    return experts_[index_of(id)];
}

ExpertMetadata & ExpertRegistry::get_mutable(ExpertID id) {
    return experts_[index_of(id)];
}

std::vector<const ExpertMetadata *> ExpertRegistry::layer(uint32_t layer) const {
    std::vector<const ExpertMetadata *> out;
    auto it = layers_.find(layer);
    if (it != layers_.end()) {
        out.reserve(it->second.size());
        for (size_t slot : it->second) out.push_back(&experts_[slot]);
    }
    return out;
}

uint32_t ExpertRegistry::expert_count(uint32_t layer) const {
    auto it = layers_.find(layer);
    return it == layers_.end() ? 0 : static_cast<uint32_t>(it->second.size());
}

uint32_t ExpertRegistry::layer_count() const {
    return static_cast<uint32_t>(layers_.size());
}

size_t ExpertRegistry::total_experts() const {
    return experts_.size();
}

void ExpertRegistry::record_access(ExpertID id, uint64_t token) {
    ExpertMetadata & meta = get_mutable(id);
    meta.access_count += 1;
    meta.last_access_token = token;
}

void ExpertRegistry::set_state(ExpertID id, ExpertState s) {
    get_mutable(id).state = s;
}

void ExpertRegistry::set_pinned(ExpertID id, bool pinned) {
    get_mutable(id).pinned = pinned;
}

void ExpertRegistry::add_resident_location(ExpertID id, MemoryLocation loc) {
    auto & locations = get_mutable(id).resident_locations;
    for (auto & existing : locations) {
        if (existing.type == loc.type && existing.device_id == loc.device_id) {
            existing = loc;
            return;
        }
    }
    locations.push_back(loc);
}

void ExpertRegistry::remove_resident_location(ExpertID id, MemoryLocation::Type type, int device_id) {
    auto & locs = get_mutable(id).resident_locations;
    locs.erase(std::remove_if(locs.begin(), locs.end(), [&](const MemoryLocation & l) {
        return l.type == type && l.device_id == device_id;
    }), locs.end());
}

} // namespace moe
