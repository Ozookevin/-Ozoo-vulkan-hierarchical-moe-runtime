#include "moe/host_cache.h"

#include "moe/lru_policy.h"

#include <utility>

namespace moe {

HostExpertCache::HostExpertCache(uint64_t capacity_bytes, std::unique_ptr<CachePolicy> policy)
    : capacity_bytes_(capacity_bytes),
      policy_(policy ? std::move(policy) : std::make_unique<LRUPolicy>()) {}

bool HostExpertCache::contains(ExpertID id) const {
    return resident_.find(id) != resident_.end();
}

uint64_t HostExpertCache::resident_bytes(ExpertID id) const {
    auto it = resident_.find(id);
    return it == resident_.end() ? 0 : it->second;
}

bool HostExpertCache::admit(ExpertID id, uint64_t bytes, uint64_t token,
                            std::vector<ExpertID> * evicted) {
    if (contains(id)) {
        touch(id, token);
        return true;
    }
    if (bytes > capacity_bytes_) return false;

    while (used_bytes_ + bytes > capacity_bytes_ && !resident_.empty()) {
        std::vector<CacheEntryView> views;
        views.reserve(resident_.size());
        for (const auto & kv : resident_) {
            CacheEntryView v;
            v.id = kv.first;
            v.bytes = kv.second;
            views.push_back(v);
        }
        auto victim = policy_->choose_eviction(views);
        if (!victim) break;  // policy refused; cannot make room
        if (evicted) evicted->push_back(*victim);
        evict(*victim);
    }

    if (used_bytes_ + bytes > capacity_bytes_) return false;

    resident_[id] = bytes;
    used_bytes_ += bytes;
    policy_->on_admit(id, token);
    return true;
}

void HostExpertCache::touch(ExpertID id, uint64_t token) {
    if (!contains(id)) return;
    policy_->on_access(id, token);
}

void HostExpertCache::evict(ExpertID id) {
    auto it = resident_.find(id);
    if (it == resident_.end()) return;
    used_bytes_ -= it->second;
    resident_.erase(it);
    policy_->on_evict(id);
}

std::vector<ExpertID> HostExpertCache::residents() const {
    std::vector<ExpertID> out;
    out.reserve(resident_.size());
    for (const auto & kv : resident_) out.push_back(kv.first);
    return out;
}

} // namespace moe
