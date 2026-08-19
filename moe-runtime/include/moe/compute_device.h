#pragma once

#include "moe/device_info.h"

#include <cstdint>

namespace moe {

// Backend-independent device interface (blueprint sections 3.1, 64). The Vulkan
// implementation (vulkan_compute_device) is added in a later phase; this header
// lets the scheduler/cache layer be written without any backend dependency.
class ComputeDevice {
public:
    virtual ~ComputeDevice() = default;

    virtual DeviceCapabilities capabilities() const = 0;

    // Allocate a persistent buffer; returns an opaque allocation id, or 0 on
    // failure. The VRAM pool (Phase 5) and persistent expert slots (Phase 14)
    // are built on top of this.
    virtual uint64_t allocate(uint64_t bytes) = 0;
    virtual void release(uint64_t allocation_id) = 0;

    virtual uint64_t total_bytes() const = 0;
    virtual uint64_t free_bytes() const = 0;

    // upload_async / execute_expert_async are intentionally deferred to the
    // Vulkan backend: their signatures depend on ggml tensor types, and adding
    // them now would be dead code. See the roadmap.
};

} // namespace moe
