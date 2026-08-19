#pragma once

#include "moe/expert_id.h"
#include "moe/memory_location.h"

#include <cstdint>

namespace moe {

enum class TransferType : uint8_t {
    STORAGE_TO_HOST,
    HOST_TO_GPU,
    GPU_TO_HOST,
    GPU_TO_GPU,
};

// One movement request through the transfer manager (blueprint section 21).
struct TransferRequest {
    ExpertID expert;
    MemoryLocation source;
    MemoryLocation destination;
    uint64_t bytes = 0;
    int priority = 0;        // higher = more urgent (see prefetch priority queue)
    bool speculative = false;
};

} // namespace moe
