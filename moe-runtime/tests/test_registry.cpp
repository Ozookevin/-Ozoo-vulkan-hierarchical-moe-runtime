#include "minitest.h"
#include "synthetic_experts.h"

#include "moe/expert_registry.h"
#include "moe/tensor_names.h"

using namespace moe;
using namespace moe_test;

MOE_TEST(parse_routed_split_expert) {
    auto p = parse_moe_tensor_name("blk.3.ffn_gate_exps.7.weight");
    MOE_CHECK(p.cls == ParsedExpertName::Class::ROUTED_SPLIT);
    MOE_CHECK_EQ(p.layer, 3u);
    MOE_CHECK_EQ(p.expert, 7u);
    MOE_CHECK_EQ(p.kind, std::string("gate"));
}

MOE_TEST(parse_routed_packed_expert) {
    auto p = parse_moe_tensor_name("blk.0.ffn_gate_exps.weight");
    MOE_CHECK(p.cls == ParsedExpertName::Class::ROUTED_PACKED);
    MOE_CHECK_EQ(p.layer, 0u);
    MOE_CHECK_EQ(p.kind, std::string("gate"));
}

MOE_TEST(parse_shared_expert_shexp) {
    auto p = parse_moe_tensor_name("blk.5.ffn_gate_shexp.weight");
    MOE_CHECK(p.cls == ParsedExpertName::Class::SHARED);
    MOE_CHECK_EQ(p.layer, 5u);
}

MOE_TEST(parse_up_and_down) {
    auto up = parse_moe_tensor_name("blk.1.ffn_up_exps.4.weight");
    auto dn = parse_moe_tensor_name("blk.1.ffn_down_exps.4.weight");
    MOE_CHECK(up.cls == ParsedExpertName::Class::ROUTED_SPLIT);
    MOE_CHECK(dn.cls == ParsedExpertName::Class::ROUTED_SPLIT);
    MOE_CHECK_EQ(up.kind, std::string("up"));
    MOE_CHECK_EQ(dn.kind, std::string("down"));
}

MOE_TEST(parse_non_expert_tensors) {
    for (const char * n : {"token_embd.weight", "blk.0.attn_q.weight",
                           "blk.0.attn_k.weight", "blk.0.ffn_gate_inp.weight",
                           "blk.0.ffn_gate_inp_shexp.weight", "blk.0.ffn_norm.weight",
                           "output.weight", "output_norm.weight"}) {
        auto p = parse_moe_tensor_name(n);
        MOE_CHECK(p.cls == ParsedExpertName::Class::NONE);
    }
}

MOE_TEST(discover_packed_expands_experts) {
    const int64_t ne[4] = {2048, 1408, 60, 1};
    const uint64_t nbytes = 2048ull * 1408ull * 2ull * 60ull;
    auto ds = discover_experts_in_tensor("blk.0.ffn_gate_exps.weight", 1000, nbytes, ne, 3, 2);

    MOE_CHECK_EQ(ds.size(), size_t(60));
    const uint64_t per = 2048ull * 1408ull * 2ull;
    MOE_CHECK_EQ(ds[0].id, (ExpertID{0, 0}));
    MOE_CHECK_EQ(ds[59].id, (ExpertID{0, 59}));
    MOE_CHECK_EQ(ds[0].storage_offset, 1000ull);
    MOE_CHECK_EQ(ds[1].storage_offset, 1000ull + per);
    MOE_CHECK_EQ(ds[59].storage_offset, 1000ull + 59ull * per);
    MOE_CHECK_EQ(ds[0].bytes, per);
}

MOE_TEST(discover_skips_shared_expert) {
    const int64_t ne[4] = {2048, 5632, 1, 1};
    auto ds = discover_experts_in_tensor("blk.2.ffn_gate_shexp.weight", 0, 2048ull * 5632ull * 2ull, ne, 2, 2);
    MOE_CHECK(ds.empty());
}

MOE_TEST(registry_build_from_synthetic) {
    const uint32_t layers = 4, experts = 8;
    auto tensors = generate_expert_tensors(layers, experts, 1024);
    ExpertRegistry reg;
    reg.add_experts(tensors);

    MOE_CHECK_EQ(reg.layer_count(), layers);
    MOE_CHECK_EQ(reg.total_experts(), size_t(layers * experts));
    MOE_CHECK_EQ(reg.expert_count(0), experts);
    MOE_CHECK_EQ(reg.expert_count(3), experts);
    MOE_CHECK_EQ(reg.expert_count(99), 0u);

    const ExpertMetadata & e = reg.get({0, 0});
    MOE_CHECK_EQ(e.storage_bytes, 3u * 1024u);   // gate + up + down
    MOE_CHECK_EQ(e.parts.size(), size_t(3));
    MOE_CHECK_EQ(e.residency_class, ResidencyClass::EXPERT_CACHEABLE);
    MOE_CHECK_EQ(e.state, ExpertState::STORAGE_ONLY);
}

MOE_TEST(registry_layer_ordering) {
    auto tensors = generate_expert_tensors(1, 16, 64);
    ExpertRegistry reg;
    reg.add_experts(tensors);
    auto lyr = reg.layer(0);
    MOE_CHECK_EQ(lyr.size(), size_t(16));
    for (size_t i = 0; i < lyr.size(); ++i) {
        MOE_CHECK_EQ(lyr[i]->id.expert, static_cast<uint32_t>(i));
    }
}

MOE_TEST(registry_missing_throws) {
    ExpertRegistry reg;
    bool threw = false;
    try { reg.get({0, 0}); } catch (const std::out_of_range &) { threw = true; }
    MOE_CHECK(threw);
}

MOE_TEST(registry_access_bookkeeping) {
    ExpertRegistry reg;
    reg.add_expert({ {1, 2}, "blk.1.ffn_gate_exps.2.weight", 0, 1024, 0, false, "gate" });
    reg.record_access({1, 2}, 42);
    reg.record_access({1, 2}, 99);
    MOE_CHECK_EQ(reg.get({1, 2}).access_count, 2u);
    MOE_CHECK_EQ(reg.get({1, 2}).last_access_token, 99u);
}

MOE_TEST(registry_residency) {
    ExpertRegistry reg;
    reg.add_expert({ {0, 1}, "blk.0.ffn_gate_exps.1.weight", 0, 1024, 0, false, "gate" });

    MemoryLocation loc;
    loc.type = MemoryLocation::Type::GPU;
    loc.device_id = 1;
    loc.valid = true;
    reg.add_resident_location({0, 1}, loc);
    reg.set_state({0, 1}, ExpertState::GPU_RESIDENT);

    MOE_CHECK_EQ(reg.get({0, 1}).resident_locations.size(), size_t(1));
    MOE_CHECK_EQ(reg.get({0, 1}).state, ExpertState::GPU_RESIDENT);

    reg.remove_resident_location({0, 1}, MemoryLocation::Type::GPU, 1);
    MOE_CHECK_EQ(reg.get({0, 1}).resident_locations.size(), size_t(0));
}
