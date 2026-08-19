#include "moe/lru_policy.h"

#include <limits>

namespace moe {

void LRUPolicy::on_admit(const ExpertID & id, uint64_t token) { last_token_[id] = token; }
void LRUPolicy::on_access(const ExpertID & id, uint64_t token) { last_token_[id] = token; }
void LRUPolicy::on_evict(const ExpertID & id) { last_token_.erase(id); }

std::optional<ExpertID> LRUPolicy::choose_eviction(const std::vector<CacheEntryView> & candidates) {
    if (candidates.empty()) return std::nullopt;

    const CacheEntryView * best = &candidates[0];
    uint64_t best_tok = std::numeric_limits<uint64_t>::max();
    for (const auto & c : candidates) {
        auto it = last_token_.find(c.id);
        uint64_t tok = (it != last_token_.end()) ? it->second : c.last_access_token;
        if (tok < best_tok) {
            best_tok = tok;
            best = &c;
        }
    }
    return best->id;
}

uint64_t LRUPolicy::last_token(const ExpertID & id) const {
    auto it = last_token_.find(id);
    return it == last_token_.end() ? 0 : it->second;
}

} // namespace moe
