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
    lookahead_layers: 2

  cache:
    policy: predictive_lru

  devices:
    auto_discover: true

    overrides:
      - id: 0
        role: primary
        reserve_vram_mb: 4096

      - id: 1
        role: secondary
        reserve_vram_mb: 4096

  host_cache:
    max_gb: 64

  storage:
    backend: mmap

  telemetry:
    enabled: true
)";

MOE_TEST(config_defaults) {
    auto c = Config::defaults();
    MOE_CHECK_EQ(c.backend, std::string("vulkan"));
    MOE_CHECK(c.moe.enabled);
    MOE_CHECK_EQ(c.moe.host_cache.max_gb, 64u);
    MOE_CHECK_EQ(c.moe.predictor.lookahead_layers, 2);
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
    MOE_CHECK_EQ(c.moe.predictor.lookahead_layers, 2);
    MOE_CHECK_EQ(c.moe.cache.policy, std::string("predictive_lru"));
    MOE_CHECK(c.moe.devices.auto_discover);

    MOE_CHECK_EQ(c.moe.devices.overrides.size(), size_t(2));
    MOE_CHECK_EQ(c.moe.devices.overrides[0].id, 0);
    MOE_CHECK_EQ(c.moe.devices.overrides[0].role, std::string("primary"));
    MOE_CHECK_EQ(c.moe.devices.overrides[0].reserve_vram_mb, 4096u);
    MOE_CHECK_EQ(c.moe.devices.overrides[1].id, 1);
    MOE_CHECK_EQ(c.moe.devices.overrides[1].role, std::string("secondary"));
    MOE_CHECK_EQ(c.moe.devices.overrides[1].reserve_vram_mb, 4096u);

    MOE_CHECK_EQ(c.moe.host_cache.max_gb, 64u);
    MOE_CHECK_EQ(c.moe.storage.backend, std::string("mmap"));
    MOE_CHECK(c.moe.telemetry.enabled);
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
