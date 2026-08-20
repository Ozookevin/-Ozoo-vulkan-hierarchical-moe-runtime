#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moe {

// Structs mirror the config.yaml shape from blueprint section 57.

struct DeviceOverride {
    int id = -1;
    std::string role;               // "primary", "secondary", ...
    uint64_t reserve_vram_mb = 0;
    uint64_t expert_weight = 1;     // relative decode-time expert work share; 0 disables execution
};

struct SchedulerConfig { std::string policy = "adaptive"; };
struct PredictorConfig {
    std::string type = "transition";
    uint64_t top_k = 0; // 0 = use the model's routed top-k
    int lookahead_layers = 2;
    uint64_t max_queue_depth = 64;
    uint64_t max_age_events = 8;
};
struct CacheConfig {
    std::string policy = "predictive_lru";
    uint64_t slots_per_layer = 16;
};
struct DevicesConfig {
    bool auto_discover = true;
    std::vector<DeviceOverride> overrides;
};
struct HostCacheConfig { uint64_t max_gb = 64; };
struct StorageConfig {
    std::string backend = "mmap";
    std::string path; // empty means the loaded GGUF path
};
struct TelemetryConfig { bool enabled = true; std::string trace_path; };

struct MoEConfig {
    bool enabled = true;
    SchedulerConfig scheduler;
    PredictorConfig predictor;
    CacheConfig cache;
    DevicesConfig devices;
    HostCacheConfig host_cache;
    StorageConfig storage;
    TelemetryConfig telemetry;
};

struct RuntimeConfig {
    std::string backend = "vulkan";
    MoEConfig moe;
};

class Config {
public:
    static RuntimeConfig defaults();

    // Minimal loader for the documented YAML subset (section 57). Supports
    // 2-space indent nesting, scalar values (string / int / bool), and the
    // list-of-map form under `overrides:`. Unknown keys are ignored; returns
    // false and sets `error` on malformed input. A full YAML parser can replace
    // this later without changing the structs.
    bool load(const std::string & text, RuntimeConfig & out, std::string & error) const;
};

} // namespace moe
