#include "moe/runtime.h"

#include "moe/lru_policy.h"

#include <algorithm>
#include <chrono>

namespace moe {

RuntimeController::RuntimeController()
    : prefetch_worker_(&RuntimeController::prefetch_worker_loop, this) {}

RuntimeController::~RuntimeController() {
    {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        stop_prefetch_worker_ = true;
    }
    prefetch_cv_.notify_all();
    if (prefetch_worker_.joinable()) prefetch_worker_.join();

    size_t wasted = 0;
    size_t cancelled = 0;
    {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        wasted = completed_prefetch_.size();
        cancelled = pending_prefetch_.size();
        completed_prefetch_.clear();
        pending_prefetch_.clear();
    }
    while (wasted-- > 0) metrics_.record_prefetch_wasted();
    while (cancelled-- > 0) metrics_.record_prefetch_cancelled();
}

void RuntimeController::configure(const RuntimeConfig & config,
                                  const std::vector<GPUDeviceInfo> & devices) {
    config_ = config;
    devices_.clear();
    devices_.reserve(devices.size());

    for (const auto & info : devices) {
        DeviceOverride override_cfg;
        bool found = false;
        for (const auto & candidate : config_.moe.devices.overrides) {
            if (candidate.id == static_cast<int>(info.logical_id)) {
                override_cfg = candidate;
                found = true;
                break;
            }
        }

        RuntimeDeviceState state;
        state.info = info;
        state.role = found && !override_cfg.role.empty() ? override_cfg.role
                                                           : (devices_.empty() ? "primary" : "secondary");
        state.reserve_vram_bytes = found ? override_cfg.reserve_vram_mb * 1024ull * 1024ull : 0;
        const uint64_t capacity = info.available_vram > state.reserve_vram_bytes
            ? info.available_vram - state.reserve_vram_bytes : 0;
        const uint64_t emergency = capacity / 20; // 5% of usable cache by default.
        state.cache = std::make_unique<GPUExpertCache>(info.logical_id, capacity, emergency);
        devices_.push_back(std::move(state));
    }

    host_cache_ = std::make_unique<HostExpertCache>(config_.moe.host_cache.max_gb * 1024ull * 1024ull * 1024ull);
}

bool RuntimeController::open_storage(const std::string & path, std::string * error) {
    if (path.empty()) return false;
    storage_ = std::make_unique<MMapStorage>();
    if (!storage_->open(path, error)) {
        storage_.reset();
        return false;
    }
    return true;
}

PlacementDecision RuntimeController::place(ExpertID id, uint64_t token, bool speculative) {
    PlacementDecision decision;
    decision.expert = id;
    decision.speculative = speculative;
    if (!registry_ || !registry_->contains(id)) return decision;

    if (consume_completed_prefetch(id, token)) {
        if (commit_host_load(id, token)) {
            metrics_.record_prefetch_useful();
        } else {
            metrics_.record_prefetch_cancelled();
        }
    }

    const auto & metadata = registry_->get(id);
    const uint64_t bytes = metadata.storage_bytes;

    // Tensor residency established by llama.cpp at model load is authoritative
    // even when it is outside the runtime's dynamic slot cache.
    for (const auto & location : metadata.resident_locations) {
        if (location.valid && location.type == MemoryLocation::Type::GPU) {
            if (speculative_host_.erase(id) != 0) metrics_.record_prefetch_useful();
            metrics_.record_gpu_hit();
            decision.source = ResidencySource::GPU;
            decision.device_id = location.device_id;
            return decision;
        }
    }
    for (auto & device : devices_) {
        if (const auto * slot = device.cache->find(id)) {
            if (speculative_host_.erase(id) != 0) metrics_.record_prefetch_useful();
            device.cache->touch(id, token);
            metrics_.record_gpu_hit();
            decision.source = ResidencySource::GPU;
            decision.device_id = static_cast<int>(device.info.logical_id);
            decision.slot = slot->slot;
            return decision;
        }
    }

    bool resident_on_host = host_cache_ && host_cache_->contains(id);
    for (const auto & location : metadata.resident_locations) {
        resident_on_host = resident_on_host ||
                (location.valid && location.type == MemoryLocation::Type::HOST);
    }
    if (resident_on_host) {
        if (speculative_host_.erase(id) != 0) metrics_.record_prefetch_useful();
        metrics_.record_ram_hit();
        for (auto & device : devices_) {
            if (bytes <= device.cache->usable_capacity()) {
                decision.source = ResidencySource::HOST_RAM;
                decision.device_id = static_cast<int>(device.info.logical_id);
                decision.needs_upload = true;
                return decision;
            }
        }
    }

    if (storage_ && storage_->size() != 0) {
        cancel_pending_prefetch(id);
        metrics_.record_storage_miss();
        for (auto & device : devices_) {
            if (bytes <= device.cache->usable_capacity()) {
                decision.source = ResidencySource::STORAGE;
                decision.device_id = static_cast<int>(device.info.logical_id);
                decision.needs_upload = true;
                decision.needs_storage_read = true;
                return decision;
            }
        }
    }
    return decision;
}

bool RuntimeController::commit_host_load(ExpertID id, uint64_t token) {
    if (!registry_ || !registry_->contains(id) || !host_cache_) return false;
    const uint64_t bytes = registry_->get(id).storage_bytes;
    std::vector<ExpertID> evicted;
    if (!host_cache_->admit(id, bytes, token, &evicted)) return false;
    for (const ExpertID victim : evicted) {
        registry_->remove_resident_location(victim, MemoryLocation::Type::HOST, -1);
        if (speculative_host_.erase(victim) != 0) metrics_.record_prefetch_wasted();
        metrics_.record_eviction();
    }
    MemoryLocation location;
    location.type = MemoryLocation::Type::HOST;
    location.bytes = bytes;
    location.valid = true;
    registry_->add_resident_location(id, location);
    metrics_.add_bytes_storage_read(bytes);
    return true;
}

bool RuntimeController::prefetch_host(ExpertID id, uint64_t token, int priority) {
    if (!registry_ || !registry_->contains(id) || !host_cache_ || !storage_) return false;
    expire_completed_prefetches(token);
    if (host_cache_->contains(id) || speculative_host_.count(id) != 0) return true;
    const auto & metadata = registry_->get(id);
    for (const auto & location : metadata.resident_locations) {
        if (location.valid && location.type == MemoryLocation::Type::GPU) return true;
    }

    {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        if (pending_prefetch_.count(id) != 0 || completed_prefetch_.count(id) != 0) return true;
        const size_t max_depth = static_cast<size_t>(config_.moe.predictor.max_queue_depth);
        if (max_depth == 0 || pending_prefetch_.size() + completed_prefetch_.size() >= max_depth) {
            metrics_.record_prefetch_cancelled();
            return false;
        }
        pending_prefetch_.insert(id);
        prefetch_queue_.push({id, token, priority, prefetch_sequence_++,
                std::chrono::steady_clock::now()});
    }
    metrics_.record_prefetch_requested();
    prefetch_cv_.notify_one();
    return true;
}

void RuntimeController::wait_for_prefetches() {
    std::unique_lock<std::mutex> lock(prefetch_mutex_);
    prefetch_idle_cv_.wait(lock, [&] {
        return pending_prefetch_.empty() && prefetch_active_ == 0;
    });
}

size_t RuntimeController::pending_prefetches() const {
    std::lock_guard<std::mutex> lock(prefetch_mutex_);
    return pending_prefetch_.size();
}

bool RuntimeController::consume_completed_prefetch(ExpertID id, uint64_t token) {
    expire_completed_prefetches(token);
    std::lock_guard<std::mutex> lock(prefetch_mutex_);
    return completed_prefetch_.erase(id) != 0;
}

void RuntimeController::expire_completed_prefetches(uint64_t token) {
    size_t expired = 0;
    {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        const uint64_t max_age = config_.moe.predictor.max_age_events;
        for (auto it = completed_prefetch_.begin(); it != completed_prefetch_.end();) {
            const bool stale = token > it->second && token - it->second > max_age;
            if (stale) {
                it = completed_prefetch_.erase(it);
                ++expired;
            } else {
                ++it;
            }
        }
    }
    while (expired-- > 0) metrics_.record_prefetch_wasted();
}

void RuntimeController::cancel_pending_prefetch(ExpertID id) {
    std::lock_guard<std::mutex> lock(prefetch_mutex_);
    if (pending_prefetch_.count(id) != 0) {
        cancelled_prefetch_.insert(id);
    }
}

void RuntimeController::prefetch_worker_loop() {
    for (;;) {
        QueuedPrefetch request;
        {
            std::unique_lock<std::mutex> lock(prefetch_mutex_);
            prefetch_cv_.wait(lock, [&] {
                return stop_prefetch_worker_ || !prefetch_queue_.empty();
            });
            if (stop_prefetch_worker_) return;
            request = prefetch_queue_.top();
            prefetch_queue_.pop();
            ++prefetch_active_;
        }

        const auto started = std::chrono::steady_clock::now();
        metrics_.add_queue_wait_ms(std::chrono::duration<double, std::milli>(
                started - request.enqueued_at).count());
        bool ok = true;
        bool cancelled_before_io = false;
        {
            std::lock_guard<std::mutex> lock(prefetch_mutex_);
            cancelled_before_io = cancelled_prefetch_.count(request.id) != 0;
        }
        if (!cancelled_before_io && registry_ && registry_->contains(request.id) && storage_) {
            const auto & metadata = registry_->get(request.id);
            for (const auto & part : metadata.parts) {
                if (!storage_->prefetch(part.storage_offset, part.bytes)) {
                    ok = false;
                    break;
                }
            }
        } else {
            ok = false;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
        metrics_.add_storage_wait_ms(elapsed);

        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(prefetch_mutex_);
            cancelled = cancelled_prefetch_.erase(request.id) != 0;
            pending_prefetch_.erase(request.id);
            if (ok && !cancelled) {
                completed_prefetch_[request.id] = request.token;
            }
            --prefetch_active_;
            if (pending_prefetch_.empty() && prefetch_active_ == 0) {
                prefetch_idle_cv_.notify_all();
            }
        }
        if (!ok || cancelled) metrics_.record_prefetch_cancelled();
    }
}

bool RuntimeController::commit_gpu_upload(ExpertID id, uint32_t device_id, uint64_t token,
                                          bool pinned, bool speculative) {
    if (!registry_ || !registry_->contains(id)) return false;
    const uint64_t bytes = registry_->get(id).storage_bytes;
    for (auto & device : devices_) {
        if (device.info.logical_id != device_id) continue;
        const auto slot = device.cache->admit(id, bytes, token, pinned, speculative);
        if (!slot) return false;
        for (const ExpertID victim : device.cache->last_evicted()) {
            registry_->remove_resident_location(victim, MemoryLocation::Type::GPU,
                                                static_cast<int>(device_id));
            metrics_.record_eviction();
        }
        MemoryLocation location;
        location.type = MemoryLocation::Type::GPU;
        location.device_id = static_cast<int>(device_id);
        location.bytes = bytes;
        location.gpu_allocation_id = slot->slot;
        location.valid = true;
        registry_->add_resident_location(id, location);
        metrics_.add_bytes_host_to_gpu(bytes);
        return true;
    }
    return false;
}

} // namespace moe
