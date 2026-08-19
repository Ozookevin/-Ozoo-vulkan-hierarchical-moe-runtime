#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace moe {

// One decode event: which experts the router selected at a layer (blueprint 27).
struct RouterEvent {
    uint64_t token_index = 0;
    uint32_t layer = 0;
    std::vector<uint16_t> expert_ids;
    std::vector<float> router_scores;  // parallel to expert_ids; may be empty
};

// Bounded ring buffer of router events (blueprint 27).
class RouterHistory {
public:
    explicit RouterHistory(size_t capacity = 4096);

    void record(const RouterEvent & e);

    // Most recent events, chronological (newest last), up to `n`.
    std::vector<RouterEvent> recent(size_t n) const;

    // Most recent event for `layer`, or std::nullopt if none seen.
    std::optional<RouterEvent> most_recent(uint32_t layer) const;

    size_t size() const { return ring_.size(); }
    bool empty() const { return ring_.empty(); }

private:
    std::deque<RouterEvent> ring_;
    size_t capacity_;
};

} // namespace moe
