#pragma once

#include <cstdint>
#include <ostream>

namespace moe {

// The three tiers of the managed hierarchy (blueprint section 4). The runtime
// does not hard-code specific tier counts; these are the generic kinds.
enum class MemoryTier : uint8_t {
    GPU      = 0,  // device VRAM (any logical GPU)
    HOST_RAM = 1,  // system RAM
    STORAGE  = 2,  // NVMe / filesystem (authoritative GGUF backing)
};

// Where one copy of an expert currently resides. An expert may have several
// copies simultaneously (residency is a set, not a single location).
struct MemoryLocation {
    enum class Type : uint8_t { GPU, HOST, STORAGE };

    Type type = Type::STORAGE;
    int device_id = -1;              // meaningful when type == GPU (logical id)
    uint64_t bytes = 0;              // bytes occupied by this copy
    void * host_ptr = nullptr;       // meaningful when type == HOST
    uint64_t gpu_allocation_id = 0;  // meaningful when type == GPU
    bool valid = false;
};

// Residency classification for every model tensor (blueprint section 13).
// Only EXPERT_CACHEABLE tensors participate in normal cache eviction.
enum class ResidencyClass : uint8_t {
    PERMANENT,         // embeddings, attention, routers, norms, head, shared experts
    EXPERT_CACHEABLE,  // routed MoE expert weights
    RUNTIME,           // KV cache, activations, scratch
    STAGING,           // SSD read / upload buffers
};

// Lifecycle state of an expert copy (blueprint section 24).
enum class ExpertState : uint8_t {
    STORAGE_ONLY,
    HOST_RESIDENT,
    GPU_RESIDENT,
    STORAGE_LOADING,
    GPU_LOADING,
    EXECUTING,
    EVICT_PENDING,
};

inline const char * to_string(MemoryTier t) {
    switch (t) {
        case MemoryTier::GPU:      return "GPU";
        case MemoryTier::HOST_RAM: return "HOST_RAM";
        case MemoryTier::STORAGE:  return "STORAGE";
    }
    return "UNKNOWN";
}

inline const char * to_string(MemoryLocation::Type t) {
    switch (t) {
        case MemoryLocation::Type::GPU:     return "GPU";
        case MemoryLocation::Type::HOST:    return "HOST";
        case MemoryLocation::Type::STORAGE: return "STORAGE";
    }
    return "UNKNOWN";
}

inline const char * to_string(ResidencyClass c) {
    switch (c) {
        case ResidencyClass::PERMANENT:        return "PERMANENT";
        case ResidencyClass::EXPERT_CACHEABLE: return "EXPERT_CACHEABLE";
        case ResidencyClass::RUNTIME:          return "RUNTIME";
        case ResidencyClass::STAGING:          return "STAGING";
    }
    return "UNKNOWN";
}

inline const char * to_string(ExpertState s) {
    switch (s) {
        case ExpertState::STORAGE_ONLY:    return "STORAGE_ONLY";
        case ExpertState::HOST_RESIDENT:   return "HOST_RESIDENT";
        case ExpertState::GPU_RESIDENT:    return "GPU_RESIDENT";
        case ExpertState::STORAGE_LOADING: return "STORAGE_LOADING";
        case ExpertState::GPU_LOADING:     return "GPU_LOADING";
        case ExpertState::EXECUTING:       return "EXECUTING";
        case ExpertState::EVICT_PENDING:   return "EVICT_PENDING";
    }
    return "UNKNOWN";
}

inline std::ostream & operator<<(std::ostream & os, MemoryTier t) {
    return os << to_string(t);
}
inline std::ostream & operator<<(std::ostream & os, MemoryLocation::Type t) {
    return os << to_string(t);
}
inline std::ostream & operator<<(std::ostream & os, ResidencyClass c) {
    return os << to_string(c);
}
inline std::ostream & operator<<(std::ostream & os, ExpertState s) {
    return os << to_string(s);
}

} // namespace moe
