#pragma once

#include <cstdint>
#include <functional>
#include <ostream>

namespace moe {

// Unique identity of one routed expert: (layer, expert index within layer).
// The MoE router remains authoritative over which expert executes; ExpertID is
// only how the cache/scheduler address experts and their weights.
struct ExpertID {
    uint32_t layer  = 0;
    uint32_t expert = 0;

    bool operator==(const ExpertID & o) const { return layer == o.layer && expert == o.expert; }
    bool operator!=(const ExpertID & o) const { return !(*this == o); }
    // Total ordering so ExpertID works as a std::map/std::set key.
    bool operator<(const ExpertID & o) const {
        if (layer != o.layer) return layer < o.layer;
        return expert < o.expert;
    }
};

inline std::ostream & operator<<(std::ostream & os, const ExpertID & id) {
    return os << "{layer=" << id.layer << ",expert=" << id.expert << "}";
}

} // namespace moe

// std::hash so ExpertID works in std::unordered_map / unordered_set.
namespace std {
template <>
struct hash<moe::ExpertID> {
    size_t operator()(const moe::ExpertID & id) const noexcept {
        // SplitMix64-style mixing of the (layer, expert) pair.
        uint64_t h = (static_cast<uint64_t>(id.layer) << 32) ^ static_cast<uint64_t>(id.expert);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};
} // namespace std
