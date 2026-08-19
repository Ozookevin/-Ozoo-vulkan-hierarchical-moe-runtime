#pragma once

#include "moe/expert_id.h"

#include <cstdint>
#include <string>
#include <vector>

namespace moe {

// Flat descriptor of one routed expert (a slice of the authoritative GGUF).
struct ExpertTensorDescriptor {
    ExpertID id;
    std::string tensor_name;      // parent tensor name (for diagnostics)
    uint64_t storage_offset = 0;  // byte offset of this expert's data in the GGUF
    uint64_t bytes = 0;           // bytes for this expert (one of gate/up/down)
    int32_t  ggml_type = 0;       // raw ggml_type id (0 == F32)
    bool     is_shared = false;   // shared experts are PERMANENT (never routed)
    std::string kind;             // "gate" / "up" / "down"
};

// Classification of one GGUF tensor's role in a MoE layer.
struct ParsedExpertName {
    enum class Class : uint8_t {
        NONE,           // not a MoE expert tensor
        ROUTED_SPLIT,   // blk.{L}.ffn_{kind}_exps.{E}.weight  (one expert per tensor)
        ROUTED_PACKED,  // blk.{L}.ffn_{kind}_exps.weight      (3D: [..., n_expert])
        SHARED,         // blk.{L}.ffn_{kind}_shexp.weight     (permanent)
    };

    Class cls = Class::NONE;
    uint32_t layer  = 0;
    uint32_t expert = 0;   // valid only for ROUTED_SPLIT
    std::string kind;      // "gate" / "up" / "down"
};

// Parse the GGUF MoE tensor-name conventions this runtime targets:
//   blk.{L}.ffn_{gate,up,down}_exps.{E}.weight  -> ROUTED_SPLIT  (legacy Mixtral)
//   blk.{L}.ffn_{gate,up,down}_exps.weight      -> ROUTED_PACKED (Qwen-MoE, DeepSeek, ...)
//   blk.{L}.ffn_{gate,up,down}_shexp.weight     -> SHARED        (Qwen-MoE shared expert)
//   anything else                                -> NONE
ParsedExpertName parse_moe_tensor_name(const std::string & name);

// Expand one GGUF tensor into routed-expert descriptors. A packed expert tensor
// (ROUTED_PACKED, 3D shape [..., n_expert]) yields n_expert descriptors — one per
// expert slice. Slices are uniform, so expert e spans bytes
//   [storage_offset + e*(nbytes/n_expert), storage_offset + (e+1)*(nbytes/n_expert)).
// Shared experts (SHARED) and non-expert tensors yield an empty vector.
std::vector<ExpertTensorDescriptor> discover_experts_in_tensor(
    const std::string & name,
    uint64_t storage_offset,
    uint64_t nbytes,
    const int64_t ne[4],
    int n_dims,
    int32_t ggml_type);

} // namespace moe
