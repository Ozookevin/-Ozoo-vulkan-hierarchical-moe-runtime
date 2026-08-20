#include "moe/gpu_cache.h"

#include "moe/lru_policy.h"

#include <algorithm>
#include <optional>

namespace moe {

GPUExpertCache::GPUExpertCache(uint32_t device_id, uint64_t capacity_bytes,
                               uint64_t emergency_reserve_bytes,
                               std::unique_ptr<CachePolicy> policy)
    : device_id_(device_id), capacity_bytes_(capacity_bytes),
      emergency_reserve_bytes_(std::min(capacity_bytes, emergency_reserve_bytes)),
      policy_(policy ? std::move(policy) : std::make_unique<LRUPolicy>()) {}

bool GPUExpertCache::contains(ExpertID id) const { return find(id) != nullptr; }

const GPUSlot * GPUExpertCache::find(ExpertID id) const {
    for (const auto & slot : slots_) if (slot.occupied && slot.expert == id) return &slot;
    return nullptr;
}

std::vector<ExpertID> GPUExpertCache::residents() const {
    std::vector<ExpertID> out;
    for (const auto & slot : slots_) if (slot.occupied) out.push_back(slot.expert);
    return out;
}

void GPUExpertCache::touch(ExpertID id, uint64_t token) {
    for (auto & slot : slots_) if (slot.occupied && slot.expert == id) {
        slot.last_access_token = token;
        policy_->on_access(id, token);
        return;
    }
}

bool GPUExpertCache::evict(ExpertID id) {
    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
        if (it->occupied && it->expert == id) {
            if (it->pinned || it->executing) return false;
            used_bytes_ -= it->bytes;
            policy_->on_evict(id);
            slots_.erase(it);
            return true;
        }
    }
    return false;
}

std::optional<GPUSlot> GPUExpertCache::admit(ExpertID id, uint64_t bytes, uint64_t token,
                                             bool pinned, bool speculative) {
    last_evicted_.clear();
    if (const auto * existing = find(id)) {
        touch(id, token);
        return *existing;
    }
    if (bytes > usable_capacity()) return std::nullopt;

    while (used_bytes_ + bytes > usable_capacity()) {
        std::vector<CacheEntryView> views;
        for (const auto & slot : slots_) {
            if (slot.occupied && !slot.pinned && !slot.executing) {
                CacheEntryView view;
                view.id = slot.expert;
                view.last_access_token = slot.last_access_token;
                view.bytes = slot.bytes;
                view.prediction_score = speculative ? 1.0 : 0.0;
                views.push_back(view);
            }
        }
        const auto victim = policy_->choose_eviction(views);
        if (!victim || !evict(*victim)) return std::nullopt;
        last_evicted_.push_back(*victim);
    }

    GPUSlot slot;
    slot.slot = next_slot_++;
    slot.expert = id;
    slot.bytes = bytes;
    slot.last_access_token = token;
    slot.occupied = true;
    slot.pinned = pinned;
    slots_.push_back(slot);
    used_bytes_ += bytes;
    policy_->on_admit(id, token);
    return slot;
}

void GPUExpertCache::clear() {
    slots_.clear();
    used_bytes_ = 0;
    last_evicted_.clear();
}

} // namespace moe
