#include "minitest.h"

#include "moe/config.h"

using namespace moe;

static const char * kExampleYaml = R"(
runtime:
  backend: vulkan

moe:
  enabled: true

  scheduler:
    policy: adaptive

  predictor:
    type: transition
    top_k: 8
    lookahead_layers: 2
    max_queue_depth: 24
    max_age_events: 6

  cache:
    policy: predictive_lru
    slots_per_layer: 12

  devices:
    auto_discover: true

    overrides:
      - id: 0
        role: primary
        reserve_vram_mb: 4096
        expert_weight: 3

      - id: 1
        role: secondary
        reserve_vram_mb: 4096
        expert_weight: 1

  host_cache:
    max_gb: 64

  storage:
    backend: mmap
    path: E:\models\test.gguf

  telemetry:
    enabled: true
    trace_path: E:\traces\moe.jsonl
)";

MOE_TEST(config_defaults) {
    auto c = Config::defaults();
    MOE_CHECK_EQ(c.backend, std::string("vulkan"));
    MOE_CHECK(c.moe.enabled);
    MOE_CHECK_EQ(c.moe.host_cache.max_gb, 64u);
    MOE_CHECK_EQ(c.moe.predictor.lookahead_layers, 2);
    MOE_CHECK_EQ(c.moe.predictor.top_k, 0u);
    MOE_CHECK_EQ(c.moe.predictor.max_queue_depth, 64u);
    MOE_CHECK_EQ(c.moe.predictor.max_age_events, 8u);
    MOE_CHECK(c.moe.devices.auto_discover);
}

MOE_TEST(config_parse_example) {
    Config cfg;
    RuntimeConfig c;
    std::string err;
    MOE_CHECK(cfg.load(kExampleYaml, c, err));

    MOE_CHECK_EQ(c.backend, std::string("vulkan"));
    MOE_CHECK(c.moe.enabled);
    MOE_CHECK_EQ(c.moe.scheduler.policy, std::string("adaptive"));
    MOE_CHECK_EQ(c.moe.predictor.type, std::string("transition"));
    MOE_CHECK_EQ(c.moe.predictor.top_k, 8u);
    MOE_CHECK_EQ(c.moe.predictor.lookahead_layers, 2);
    MOE_CHECK_EQ(c.moe.predictor.max_queue_depth, 24u);
    MOE_CHECK_EQ(c.moe.predictor.max_age_events, 6u);
    MOE_CHECK_EQ(c.moe.cache.policy, std::string("predictive_lru"));
    MOE_CHECK_EQ(c.moe.cache.slots_per_layer, 12u);
    MOE_CHECK(c.moe.devices.auto_discover);

    MOE_CHECK_EQ(c.moe.devices.overrides.size(), size_t(2));
    MOE_CHECK_EQ(c.moe.devices.overrides[0].id, 0);
    MOE_CHECK_EQ(c.moe.devices.overrides[0].role, std::string("primary"));
    MOE_CHECK_EQ(c.moe.devices.overrides[0].reserve_vram_mb, 4096u);
    MOE_CHECK_EQ(c.moe.devices.overrides[0].expert_weight, 3u);
    MOE_CHECK_EQ(c.moe.devices.overrides[1].id, 1);
    MOE_CHECK_EQ(c.moe.devices.overrides[1].role, std::string("secondary"));
    MOE_CHECK_EQ(c.moe.devices.overrides[1].reserve_vram_mb, 4096u);
    MOE_CHECK_EQ(c.moe.devices.overrides[1].expert_weight, 1u);

    MOE_CHECK_EQ(c.moe.host_cache.max_gb, 64u);
    MOE_CHECK_EQ(c.moe.storage.backend, std::string("mmap"));
    MOE_CHECK_EQ(c.moe.storage.path, std::string("E:\\models\\test.gguf"));
    MOE_CHECK(c.moe.telemetry.enabled);
    MOE_CHECK_EQ(c.moe.telemetry.trace_path, std::string("E:\\traces\\moe.jsonl"));
}

MOE_TEST(config_ignores_unknown_keys) {
    Config cfg;
    RuntimeConfig c;
    std::string err;
    MOE_CHECK(cfg.load("moe:\n  enabled: false\n  something_new: 42\n", c, err));
    MOE_CHECK(!c.moe.enabled);
}

MOE_TEST(config_rejects_malformed) {
    Config cfg;
    RuntimeConfig c;
    std::string err;
    MOE_CHECK(!cfg.load("moe:\n  enabled: notabool\n", c, err));
    MOE_CHECK(!err.empty());
}

MOE_TEST(config_rejects_bad_list_item) {
    Config cfg;
    RuntimeConfig c;
    std::string err;
    MOE_CHECK(!cfg.load("- id: 0\n", c, err));  // list item not under overrides
}
