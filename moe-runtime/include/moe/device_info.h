#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moe {

// Static + benchmarked description of one GPU (blueprint section 8). Filled by
// Vulkan physical-device enumeration (Phase 1) and hardware benchmarks (Phase 2).
struct GPUDeviceInfo {
    uint32_t logical_id = 0;
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;

    uint64_t total_vram     = 0;
    uint64_t available_vram = 0;

    double compute_score = 1.0;  // relative, 1.0 = reference device

    double host_to_device_gbps = 0.0;
    double device_to_host_gbps = 0.0;

    // peer_transfer_gbps[peer_logical_id]; use -1.0 for "unknown / no direct link".
    std::vector<double> peer_transfer_gbps;

    bool supports_fp16 = false;
    bool supports_int8 = false;

    bool supports_timeline_semaphore     = false;
    bool supports_buffer_device_address  = false;
};

// Capabilities the scheduler cares about, decoupled from any specific backend.
// Populated from vkGetPhysicalDeviceProperties in the Vulkan backend.
struct DeviceCapabilities {
    bool supports_compute  = true;
    bool supports_transfer = true;
    uint32_t max_compute_workgroup_size = 0;
};

} // namespace moe
