#pragma once

#include "moe/config.h"
#include "moe/device_info.h"
#include "moe/expert_registry.h"
#include "moe/gpu_cache.h"
#include "moe/host_cache.h"
#include "moe/metrics.h"
#include "moe/mmap_storage.h"

#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <map>
#include <mutex>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace moe {

enum class ResidencySource : uint8_t { GPU, HOST_RAM, STORAGE, UNAVAILABLE };

struct PlacementDecision {
    ExpertID expert{};
    ResidencySource source = ResidencySource::UNAVAILABLE;
    int device_id = -1;
    uint32_t slot = 0;
    bool speculative = false;
    bool needs_upload = false;
    bool needs_storage_read = false;
};

struct RuntimeDeviceState {
    GPUDeviceInfo info;
    std::string role;
    uint64_t reserve_vram_bytes = 0;
    std::unique_ptr<GPUExpertCache> cache;
};

// Backend-neutral runtime control plane. It is deliberately usable without a
// Vulkan include: the Vulkan/ggml adapter supplies GPUDeviceInfo and performs
// the actual buffer upload after placement has been selected.
class RuntimeController {
public:
    RuntimeController();
    ~RuntimeController();

    RuntimeController(const RuntimeController &) = delete;
    RuntimeController & operator=(const RuntimeController &) = delete;

    void configure(const RuntimeConfig & config, const std::vector<GPUDeviceInfo> & devices);
    void attach_registry(ExpertRegistry * registry) { registry_ = registry; }
    bool open_storage(const std::string & path, std::string * error = nullptr);

    const RuntimeConfig & config() const { return config_; }
    const std::vector<RuntimeDeviceState> & devices() const { return devices_; }
    const HostExpertCache * host_cache() const { return host_cache_.get(); }
    const MMapStorage * storage() const { return storage_.get(); }
    Metrics & metrics() { return metrics_; }
    const Metrics & metrics() const { return metrics_; }

    // Chooses a resident GPU first, then the configured host tier, then the
    // authoritative storage tier. This is the single decision seam used by
    // synchronous misses and the future asynchronous transfer manager.
    PlacementDecision place(ExpertID id, uint64_t token = 0, bool speculative = false);

    // Transfer adapters commit residency only after the bytes are actually
    // available. Planning a miss must never manufacture a future cache hit.
    bool commit_host_load(ExpertID id, uint64_t token = 0);
    bool prefetch_host(ExpertID id, uint64_t token = 0, int priority = 0);
    void wait_for_prefetches();
    size_t pending_prefetches() const;
    bool commit_gpu_upload(ExpertID id, uint32_t device_id, uint64_t token = 0,
                           bool pinned = false, bool speculative = false);

private:
    struct QueuedPrefetch {
        ExpertID id;
        uint64_t token = 0;
        int priority = 0;
        uint64_t sequence = 0;
        std::chrono::steady_clock::time_point enqueued_at;
    };
    struct PrefetchPriority {
        bool operator()(const QueuedPrefetch & a, const QueuedPrefetch & b) const {
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.sequence > b.sequence;
        }
    };

    void prefetch_worker_loop();
    bool consume_completed_prefetch(ExpertID id, uint64_t token);
    void cancel_pending_prefetch(ExpertID id);
    void expire_completed_prefetches(uint64_t token);

    RuntimeConfig config_;
    ExpertRegistry * registry_ = nullptr;
    std::vector<RuntimeDeviceState> devices_;
    std::unique_ptr<HostExpertCache> host_cache_;
    std::unique_ptr<MMapStorage> storage_;
    std::set<ExpertID> speculative_host_;
    Metrics metrics_;

    mutable std::mutex prefetch_mutex_;
    std::condition_variable prefetch_cv_;
    std::condition_variable prefetch_idle_cv_;
    std::priority_queue<QueuedPrefetch, std::vector<QueuedPrefetch>, PrefetchPriority> prefetch_queue_;
    std::set<ExpertID> pending_prefetch_;
    std::map<ExpertID, uint64_t> completed_prefetch_;
    std::set<ExpertID> cancelled_prefetch_;
    uint64_t prefetch_sequence_ = 0;
    size_t prefetch_active_ = 0;
    bool stop_prefetch_worker_ = false;
    std::thread prefetch_worker_;
};

} // namespace moe
