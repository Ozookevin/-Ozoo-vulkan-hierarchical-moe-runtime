#pragma once

#include "moe/expert_id.h"
#include "moe/memory_location.h"

#include <cstdint>
#include <string>
#include <vector>

namespace moe {

// ggml quantization type without depending on ggml headers. ggml_type is the
// raw numeric id (0 == GGML_TYPE_F32, ...); name is a diagnostic label.
struct QuantType {
    int32_t ggml_type = 0;
    std::string name = "f32";
};

// One constituent tensor of a routed expert (e.g. gate/up/down projection).
struct ExpertTensorPart {
    std::string name;
    uint64_t storage_offset = 0;  // byte offset within the GGUF blob
    uint64_t bytes = 0;
    int32_t  ggml_type = 0;
    std::string kind;             // "gate" / "up" / "down" ("" if unknown)
};

// Authoritative per-expert metadata (blueprint section 8). Populated by GGUF
// expert discovery; the bookkeeping fields are updated by cache/scheduler.
struct ExpertMetadata {
    ExpertID id;

    uint64_t storage_offset = 0;  // offset of the first constituent tensor
    uint64_t storage_bytes  = 0;  // total bytes across constituent tensors

    QuantType quant;              // quant of the first constituent tensor

    std::vector<ExpertTensorPart> parts;  // constituent tensors
    std::string representative_tensor;    // first-seen tensor name (diagnostics)

    uint64_t access_count      = 0;
    uint64_t last_access_token = 0;  // monotonic token counter; drives LRU order

    double recent_frequency = 0.0;
    double global_frequency = 0.0;
    double prediction_score = 0.0;

    bool pinned = false;

    // Canonical residency state. The derived flags mirror the blueprint's
    // executing / transfer_in_progress booleans without a second source of truth.
    ExpertState state = ExpertState::STORAGE_ONLY;

    ResidencyClass residency_class = ResidencyClass::EXPERT_CACHEABLE;

    std::vector<MemoryLocation> resident_locations;

    bool executing() const { return state == ExpertState::EXECUTING; }
    bool transfer_in_progress() const {
        return state == ExpertState::STORAGE_LOADING || state == ExpertState::GPU_LOADING;
    }
};

} // namespace moe
