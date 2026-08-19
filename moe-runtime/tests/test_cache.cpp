#include "minitest.h"

#include "moe/host_cache.h"
#include "moe/hybrid_policy.h"
#include "moe/lfu_policy.h"
#include "moe/lru_policy.h"

using namespace moe;

static std::vector<CacheEntryView> views_for(std::initializer_list<ExpertID> ids) {
    std::vector<CacheEntryView> v;
    for (const auto & id : ids) v.push_back(CacheEntryView{id});
    return v;
}

MOE_TEST(lru_evicts_least_recent) {
    LRUPolicy p;
    p.on_admit({0, 0}, 1);
    p.on_admit({0, 1}, 2);
    p.on_admit({0, 2}, 3);
    p.on_access({0, 0}, 10);   // {0,0} becomes most-recently-used
    auto victim = p.choose_eviction(views_for({{0, 0}, {0, 1}, {0, 2}}));
    MOE_CHECK(victim.has_value());
    MOE_CHECK_EQ(*victim, (ExpertID{0, 1}));
}

MOE_TEST(lru_empty_returns_nullopt) {
    LRUPolicy p;
    auto victim = p.choose_eviction({});
    MOE_CHECK(!victim.has_value());
}

MOE_TEST(lfu_evicts_least_frequent) {
    LFUPolicy p;
    p.on_admit({0, 0}, 1);
    p.on_admit({0, 1}, 1);
    p.on_admit({0, 2}, 1);
    p.on_access({0, 0}, 2);
    p.on_access({0, 0}, 3);
    p.on_access({0, 2}, 2);
    auto victim = p.choose_eviction(views_for({{0, 0}, {0, 1}, {0, 2}}));
    MOE_CHECK(victim.has_value());
    MOE_CHECK_EQ(*victim, (ExpertID{0, 1}));  // count 1 vs {0,0}=2, {0,2}=2
}

MOE_TEST(hybrid_reduces_to_lru_when_freq_weight_zero) {
    HybridPolicy p(1.0, 0.0);
    p.on_admit({0, 0}, 1);
    p.on_admit({0, 1}, 2);
    p.on_admit({0, 2}, 3);
    p.on_access({0, 0}, 10);
    p.on_access({0, 0}, 11);
    auto victim = p.choose_eviction(views_for({{0, 0}, {0, 1}, {0, 2}}));
    MOE_CHECK(victim.has_value());
    MOE_CHECK_EQ(*victim, (ExpertID{0, 1}));  // oldest last-token, despite freq
}

MOE_TEST(hybrid_reduces_to_lfu_when_recency_weight_zero) {
    HybridPolicy p(0.0, 1.0);
    p.on_admit({0, 0}, 1);
    p.on_admit({0, 1}, 2);
    p.on_admit({0, 2}, 3);
    p.on_access({0, 0}, 10);
    p.on_access({0, 0}, 11);
    p.on_access({0, 2}, 10);
    auto victim = p.choose_eviction(views_for({{0, 0}, {0, 1}, {0, 2}}));
    MOE_CHECK(victim.has_value());
    MOE_CHECK_EQ(*victim, (ExpertID{0, 1}));  // count 1 vs {0,0}=2, {0,2}=2
}

MOE_TEST(host_cache_capacity_and_lru_eviction) {
    HostExpertCache cache(300);
    MOE_CHECK(cache.admit({0, 0}, 100, 1));
    MOE_CHECK(cache.admit({0, 1}, 100, 2));
    MOE_CHECK(cache.admit({0, 2}, 100, 3));
    MOE_CHECK_EQ(cache.used(), 300u);
    MOE_CHECK_EQ(cache.resident_count(), size_t(3));

    cache.touch({0, 0}, 10);  // make {0,0} most recent

    MOE_CHECK(cache.admit({0, 3}, 100, 4));  // forces eviction of LRU = {0,1}
    MOE_CHECK_EQ(cache.used(), 300u);
    MOE_CHECK(cache.contains({0, 0}));
    MOE_CHECK(!cache.contains({0, 1}));
    MOE_CHECK(cache.contains({0, 2}));
    MOE_CHECK(cache.contains({0, 3}));
}

MOE_TEST(host_cache_rejects_oversize) {
    HostExpertCache cache(100);
    MOE_CHECK(!cache.admit({0, 0}, 200, 0));
    MOE_CHECK_EQ(cache.used(), 0u);
    MOE_CHECK_EQ(cache.resident_count(), size_t(0));
}
