#include "minitest.h"

#include "moe/gpu_cache.h"
#include "moe/mmap_storage.h"

#include <cstdio>
#include <fstream>
#include <string>

using namespace moe;

MOE_TEST(gpu_cache_reserves_emergency_space_and_evicts) {
    GPUExpertCache cache(3, 100, 20);
    const ExpertID a{0, 0};
    const ExpertID b{0, 1};
    const ExpertID c{0, 2};
    MOE_CHECK(cache.admit(a, 40, 1).has_value());
    MOE_CHECK(cache.admit(b, 40, 2).has_value());
    MOE_CHECK(cache.used() == 80u);
    MOE_CHECK(cache.admit(c, 40, 3).has_value());
    MOE_CHECK(!cache.contains(a));
    MOE_CHECK(cache.contains(b));
    MOE_CHECK(cache.contains(c));
    MOE_CHECK(cache.used() == 80u);
    MOE_CHECK(!cache.admit({0, 9}, 81, 4).has_value());
}

MOE_TEST(gpu_cache_does_not_evict_pinned_or_executing) {
    GPUExpertCache cache(0, 100, 0);
    const ExpertID pinned{1, 0};
    const ExpertID executing{1, 1};
    MOE_CHECK(cache.admit(pinned, 50, 1, true).has_value());
    MOE_CHECK(cache.admit(executing, 40, 2).has_value());
    auto * slot = const_cast<GPUSlot *>(cache.find(executing));
    MOE_CHECK(slot != nullptr);
    slot->executing = true;
    MOE_CHECK(!cache.admit({1, 2}, 60, 3).has_value());
}

MOE_TEST(gpu_cache_reports_evictions_for_registry_sync) {
    GPUExpertCache cache(0, 100, 0);
    MOE_CHECK(cache.admit({0, 0}, 60, 1).has_value());
    MOE_CHECK(cache.admit({0, 1}, 60, 2).has_value());
    MOE_CHECK_EQ(cache.last_evicted().size(), size_t(1));
    MOE_CHECK_EQ(cache.last_evicted()[0], (ExpertID{0, 0}));
}

MOE_TEST(mmap_storage_reads_and_rejects_out_of_bounds) {
    const std::string path = "moe_runtime_mmap_test.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out << "0123456789abcdef";
    }
    MMapStorage storage;
    std::string error;
    MOE_CHECK(storage.open(path, &error));
    MOE_CHECK(storage.size() == 16u);
    char data[5]{};
    MOE_CHECK(storage.read(4, data, 4));
    MOE_CHECK_EQ(std::string(data, 4), std::string("4567"));
    MOE_CHECK(!storage.read(14, data, 4));
    MOE_CHECK(storage.view(8, 8) != nullptr);
    MOE_CHECK(storage.view(8, 9) == nullptr);
    MOE_CHECK(storage.prefetch(0, 16));
    MOE_CHECK(storage.prefetch(16, 0));
    MOE_CHECK(!storage.prefetch(12, 8));
    storage.close();
    std::remove(path.c_str());
}
