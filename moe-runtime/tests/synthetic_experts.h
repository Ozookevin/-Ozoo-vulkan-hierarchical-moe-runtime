#pragma once

// Synthetic MoE test harness (blueprint section 54). Generates deterministic
// expert-tensor descriptors and router selection sequences so cache / predictor
// / scheduler logic can be exercised without a real GGUF model or GPU.

#include "moe/tensor_names.h"

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace moe_test {

// Build a synthetic MoE model: `layers` x `experts_per_layer` experts, each
// split into gate/up/down tensors of `bytes_per_part` bytes. Offsets are laid
// out contiguously in tensor order (mimics a GGUF blob).
inline std::vector<moe::ExpertTensorDescriptor> generate_expert_tensors(
    uint32_t layers, uint32_t experts_per_layer, uint64_t bytes_per_part) {
    std::vector<moe::ExpertTensorDescriptor> out;
    const char * kinds[3] = {"gate", "up", "down"};
    uint64_t offset = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t e = 0; e < experts_per_layer; ++e) {
            for (int k = 0; k < 3; ++k) {
                moe::ExpertTensorDescriptor d;
                d.id = {l, e};
                d.kind = kinds[k];
                d.tensor_name = "blk." + std::to_string(l) + ".ffn_" +
                                std::string(kinds[k]) + "_exps." +
                                std::to_string(e) + ".weight";
                d.storage_offset = offset;
                d.bytes = bytes_per_part;
                d.ggml_type = 0;
                d.is_shared = false;
                out.push_back(d);
                offset += bytes_per_part;
            }
        }
    }
    return out;
}

// Routing patterns from blueprint section 54. Each returns a deterministic
// sequence of (layer, expert) selections of the given length, using `seed`.
enum class RoutingPattern {
    A_HOT_SET,     // 80% from a small hot set, 20% random
    B_RANDOM,      // uniform random (no locality)
    C_SEQUENTIAL,  // E0 -> E1 -> E2 -> ...
    D_TOPIC_SHIFT, // first half hot set A, second half hot set B
    E_THRASH,      // uniform random over all experts (worst case for any cache)
};

inline std::vector<std::pair<uint32_t, uint16_t>> generate_routing(
    RoutingPattern pattern, uint32_t layers, uint32_t experts_per_layer,
    uint32_t length, uint64_t seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::vector<std::pair<uint32_t, uint16_t>> out;
    out.reserve(length);

    const uint32_t hot_set_size = std::min<uint32_t>(16, experts_per_layer);

    for (uint32_t t = 0; t < length; ++t) {
        const uint32_t layer = t % layers;
        uint16_t expert = 0;

        switch (pattern) {
            case RoutingPattern::A_HOT_SET: {
                const bool hot = (rng() % 100) < 80;
                expert = hot ? static_cast<uint16_t>(rng() % hot_set_size)
                             : static_cast<uint16_t>(rng() % experts_per_layer);
                break;
            }
            case RoutingPattern::B_RANDOM:
            case RoutingPattern::E_THRASH: {
                expert = static_cast<uint16_t>(rng() % experts_per_layer);
                break;
            }
            case RoutingPattern::C_SEQUENTIAL: {
                expert = static_cast<uint16_t>(t % experts_per_layer);
                break;
            }
            case RoutingPattern::D_TOPIC_SHIFT: {
                const uint32_t half = length / 2;
                const uint32_t set_base = (t < half) ? 0 : (experts_per_layer / 2);
                const uint32_t set_size = std::min<uint32_t>(16, experts_per_layer / 2);
                expert = static_cast<uint16_t>(set_base + (rng() % set_size));
                break;
            }
        }
        out.emplace_back(layer, expert);
    }
    return out;
}

} // namespace moe_test
