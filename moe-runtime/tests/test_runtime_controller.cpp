#include "minitest.h"

#include "moe/runtime.h"

#include <cstdio>
#include <fstream>

using namespace moe;

MOE_TEST(runtime_controller_prefers_gpu_then_host_then_storage) {
    RuntimeConfig config;
    config.moe.host_cache.max_gb = 1;
    config.moe.devices.overrides.push_back({0, "primary", 0});

    GPUDeviceInfo info;
    info.logical_id = 0;
    info.name = "test-gpu";
    info.available_vram = 1024 * 1024;

    ExpertRegistry registry;
    ExpertTensorDescriptor desc;
    desc.id = {0, 0};
    desc.storage_offset = 0;
    desc.bytes = 128;
    desc.tensor_name = "blk.0.ffn_gate_exps.weight";
    registry.add_expert(desc);

    RuntimeController runtime;
    runtime.configure(config, {info});
    runtime.attach_registry(&registry);
    const char * path = "moe_runtime_controller_test.bin";
    { std::ofstream out(path, std::ios::binary); out << "x"; }
    MOE_CHECK(runtime.open_storage(path));
    MOE_CHECK(runtime.place({0, 0}, 1).needs_storage_read);
    MOE_CHECK(runtime.place({0, 0}, 2).source == ResidencySource::STORAGE);
    MOE_CHECK(runtime.commit_host_load({0, 0}, 2));
    MOE_CHECK(runtime.place({0, 0}, 3).source == ResidencySource::HOST_RAM);
    MOE_CHECK(runtime.commit_gpu_upload({0, 0}, 0, 3));
    MOE_CHECK(runtime.place({0, 0}, 4).source == ResidencySource::GPU);
    std::remove(path);
}

MOE_TEST(runtime_controller_reports_unavailable_without_storage) {
    RuntimeConfig config;
    GPUDeviceInfo info;
    info.logical_id = 0;
    info.available_vram = 0;
    ExpertRegistry registry;
    ExpertTensorDescriptor desc;
    desc.id = {0, 1};
    desc.bytes = 128;
    desc.tensor_name = "blk.0.ffn_up_exps.weight";
    registry.add_expert(desc);

    RuntimeController runtime;
    runtime.configure(config, {info});
    runtime.attach_registry(&registry);
    MOE_CHECK(runtime.place({0, 1}).source == ResidencySource::UNAVAILABLE);
}

MOE_TEST(runtime_controller_host_eviction_removes_stale_residency) {
    RuntimeConfig config;
    config.moe.host_cache.max_gb = 1;

    GPUDeviceInfo info;
    info.logical_id = 0;
    info.available_vram = 2ull * 1024 * 1024 * 1024;

    ExpertRegistry registry;
    for (uint16_t expert = 0; expert < 2; ++expert) {
        ExpertTensorDescriptor desc;
        desc.id = {0, expert};
        desc.storage_offset = expert;
        desc.bytes = 700ull * 1024 * 1024;
        desc.tensor_name = "blk.0.ffn_up_exps.weight";
        registry.add_expert(desc);
    }

    RuntimeController runtime;
    runtime.configure(config, {info});
    runtime.attach_registry(&registry);
    const char * path = "moe_runtime_host_eviction_test.bin";
    { std::ofstream out(path, std::ios::binary); out << "xx"; }
    MOE_CHECK(runtime.open_storage(path));

    MOE_CHECK(runtime.commit_host_load({0, 0}, 1));
    MOE_CHECK(runtime.place({0, 0}, 2).source == ResidencySource::HOST_RAM);
    MOE_CHECK(runtime.commit_host_load({0, 1}, 3));
    MOE_CHECK(runtime.place({0, 0}, 4).source == ResidencySource::STORAGE);
    MOE_CHECK(runtime.place({0, 1}, 4).source == ResidencySource::HOST_RAM);
    MOE_CHECK_EQ(runtime.host_cache()->used(), 700ull * 1024 * 1024);
    MOE_CHECK(runtime.metrics().snapshot().evictions >= 1);
    std::remove(path);
}

MOE_TEST(runtime_controller_tracks_useful_host_prefetch) {
    RuntimeConfig config;
    config.moe.host_cache.max_gb = 1;
    GPUDeviceInfo info;
    info.logical_id = 0;
    info.available_vram = 1024 * 1024;

    ExpertRegistry registry;
    ExpertTensorDescriptor desc;
    desc.id = {0, 0};
    desc.storage_offset = 0;
    desc.bytes = 128;
    desc.tensor_name = "blk.0.ffn_gate_exps.weight";
    registry.add_expert(desc);

    RuntimeController runtime;
    runtime.configure(config, {info});
    runtime.attach_registry(&registry);
    const char * path = "moe_runtime_prefetch_test.bin";
    { std::ofstream out(path, std::ios::binary); out << std::string(128, 'p'); }
    MOE_CHECK(runtime.open_storage(path));
    MOE_CHECK(runtime.prefetch_host({0, 0}, 1));
    MOE_CHECK_EQ(runtime.metrics().snapshot().prefetch_requested, 1u);
    runtime.wait_for_prefetches();
    MOE_CHECK_EQ(runtime.pending_prefetches(), 0u);
    MOE_CHECK(runtime.place({0, 0}, 2).source == ResidencySource::HOST_RAM);
    MOE_CHECK_EQ(runtime.metrics().snapshot().prefetch_useful, 1u);
    MOE_CHECK_EQ(runtime.metrics().snapshot().prefetch_wasted, 0u);
    std::remove(path);
}

MOE_TEST(runtime_controller_expires_unused_prefetch) {
    RuntimeConfig config;
    config.moe.host_cache.max_gb = 1;
    config.moe.predictor.max_age_events = 2;
    GPUDeviceInfo info;
    info.logical_id = 0;
    info.available_vram = 1024 * 1024;

    ExpertRegistry registry;
    for (uint16_t expert = 0; expert < 2; ++expert) {
        ExpertTensorDescriptor desc;
        desc.id = {0, expert};
        desc.storage_offset = expert * 128;
        desc.bytes = 128;
        desc.tensor_name = "blk.0.ffn_gate_exps.weight";
        registry.add_expert(desc);
    }

    RuntimeController runtime;
    runtime.configure(config, {info});
    runtime.attach_registry(&registry);
    const char * path = "moe_runtime_prefetch_expiry_test.bin";
    { std::ofstream out(path, std::ios::binary); out << std::string(256, 'p'); }
    MOE_CHECK(runtime.open_storage(path));
    MOE_CHECK(runtime.prefetch_host({0, 0}, 1));
    runtime.wait_for_prefetches();
    MOE_CHECK(runtime.prefetch_host({0, 1}, 10));
    MOE_CHECK_EQ(runtime.metrics().snapshot().prefetch_wasted, 1u);
    runtime.wait_for_prefetches();
    std::remove(path);
}
