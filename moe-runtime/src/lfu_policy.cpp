#include "moe/lfu_policy.h"

#include <limits>

namespace moe {

void LFUPolicy::on_admit(const ExpertID & id, uint64_t token) {
    count_[id] = 1;
    last_token_[id] = token;
}

void LFUPolicy::on_access(const ExpertID & id, uint64_t token) {
    count_[id] += 1;
    last_token_[id] = token;
}

void LFUPolicy::on_evict(const ExpertID & id) {
    count_.erase(id);
    last_token_.erase(id);
}

std::optional<ExpertID> LFUPolicy::choose_eviction(const std::vector<CacheEntryView> & candidates) {
    if (candidates.empty()) return std::nullopt;

    const CacheEntryView * best = &candidates[0];
    uint64_t best_count = std::numeric_limits<uint64_t>::max();
    uint64_t best_tok   = std::numeric_limits<uint64_t>::max();

    for (const auto & c : candidates) {
        auto it = count_.find(c.id);
        uint64_t cnt = (it != count_.end()) ? it->second : c.access_count;
        auto lit = last_token_.find(c.id);
        uint64_t tok = (lit != last_token_.end()) ? lit->second : c.last_access_token;

        if (cnt < best_count || (cnt == best_count && tok < best_tok)) {
            best_count = cnt;
            best_tok = tok;
            best = &c;
        }
    }
    return best->id;
}

uint64_t LFUPolicy::access_count(const ExpertID & id) const {
    auto it = count_.find(id);
    return it == count_.end() ? 0 : it->second;
}

} // namespace moe
