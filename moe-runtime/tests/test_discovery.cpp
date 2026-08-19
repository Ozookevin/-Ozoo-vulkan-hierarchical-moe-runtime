#include "minitest.h"

#include "moe/expert_registry.h"
#include "moe/tensor_names.h"

#include <string>
#include <vector>

using namespace moe;

// Simulate the exact GGUF tensor stream a Qwen1.5-MoE model produces:
//   - routed experts are PACKED 3D tensors: ffn_{gate,up,down}_exps.weight [n_embd, ffn, n_expert]
//   - shared experts use a _shexp suffix (permanent, skipped)
//   - the router gate is ffn_gate_inp.weight (skipped)
// and verify the registry discovers exactly layers*n_expert routed experts.
static std::vector<ExpertTensorDescriptor> discover_qwen_moe_tensors() {
    std::vector<ExpertTensorDescriptor> out;
    const int64_t ne[4] = {2048, 1408, 60, 1};  // [n_embd, ffn, n_expert]
    const uint32_t layers  = 3;
    const uint32_t n_expert = 60;
    const uint64_t per_expert = 2048ull * 1408ull * 2ull;          // F16 slice
    const uint64_t packed_bytes = per_expert * n_expert;           // full 3D tensor
    uint64_t off = 0;

    auto feed = [&](const std::string & name, uint64_t nbytes,
                    const int64_t ne_[4], int n_dims, int32_t type) {
        auto ds = discover_experts_in_tensor(name, off, nbytes, ne_, n_dims, type);
        out.insert(out.end(), ds.begin(), ds.end());
        off += nbytes;
    };

    // non-expert tensors
    feed("token_embd.weight", 151936ull * 2048ull * 2ull, ne, 2, 1);
    feed("output_norm.weight", 2048ull * 2ull, ne, 1, 1);
    feed("output.weight", 151936ull * 2048ull * 2ull, ne, 2, 1);

    for (uint32_t l = 0; l < layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        feed(b + "attn_norm.weight", 2048ull * 2ull, ne, 1, 1);
        feed(b + "attn_q.weight", 2048ull * 2048ull * 2ull, ne, 2, 2);
        feed(b + "attn_k.weight", 2048ull * 256ull * 2ull, ne, 2, 2);
        feed(b + "attn_v.weight", 2048ull * 256ull * 2ull, ne, 2, 2);
        feed(b + "attn_output.weight", 2048ull * 2048ull * 2ull, ne, 2, 2);
        feed(b + "ffn_norm.weight", 2048ull * 2ull, ne, 1, 1);
        feed(b + "ffn_gate_inp.weight", 2048ull * n_expert * 2ull, ne, 2, 1);  // router

        // PACKED routed experts (3D): one descriptor per expert slice.
        feed(b + "ffn_gate_exps.weight", packed_bytes, ne, 3, 2);
        feed(b + "ffn_up_exps.weight",   packed_bytes, ne, 3, 2);
        feed(b + "ffn_down_exps.weight", packed_bytes, ne, 3, 2);

        // SHARED experts (_shexp suffix, 2D) — permanent, skipped.
        feed(b + "ffn_gate_shexp.weight", 2048ull * 5632ull * 2ull, ne, 2, 2);
        feed(b + "ffn_up_shexp.weight",   2048ull * 5632ull * 2ull, ne, 2, 2);
        feed(b + "ffn_down_shexp.weight", 5632ull * 2048ull * 2ull, ne, 2, 2);
    }
    return out;
}

MOE_TEST(qwen_moe_packed_discovery) {
    auto descs = discover_qwen_moe_tensors();
    ExpertRegistry reg;
    reg.add_experts(descs);

    MOE_CHECK_EQ(reg.layer_count(), 3u);
    MOE_CHECK_EQ(reg.expert_count(0), 60u);
    MOE_CHECK_EQ(reg.expert_count(2), 60u);
    MOE_CHECK_EQ(reg.total_experts(), size_t(3 * 60));

    // Each routed expert is gate + up + down = 3 slices, all EXPERT_CACHEABLE.
    const ExpertMetadata & e = reg.get({1, 3});
    MOE_CHECK_EQ(e.parts.size(), size_t(3));
    MOE_CHECK_EQ(e.residency_class, ResidencyClass::EXPERT_CACHEABLE);
    MOE_CHECK(e.storage_offset > 0);
    MOE_CHECK_EQ(e.storage_bytes, 3ull * 2048ull * 1408ull * 2ull);
}

MOE_TEST(qwen_moe_skips_shared_and_router) {
    auto descs = discover_qwen_moe_tensors();
    for (const auto & d : descs) {
        MOE_CHECK(!d.is_shared);
        MOE_CHECK(d.tensor_name.find("shexp") == std::string::npos);
        MOE_CHECK(d.tensor_name.find("gate_inp") == std::string::npos);
    }
    // 3 layers x 60 experts x (gate + up + down).
    MOE_CHECK_EQ(descs.size(), size_t(3 * 60 * 3));
}

MOE_TEST(packed_expert_offsets_are_uniform) {
    const int64_t ne[4] = {2048, 1408, 60, 1};
    const uint64_t per = 2048ull * 1408ull * 2ull;
    const uint64_t nbytes = per * 60ull;
    auto ds = discover_experts_in_tensor("blk.0.ffn_gate_exps.weight", 1000, nbytes, ne, 3, 2);

    MOE_CHECK_EQ(ds.size(), size_t(60));
    MOE_CHECK_EQ(ds[0].storage_offset, 1000ull);
    MOE_CHECK_EQ(ds[1].storage_offset, 1000ull + per);
    MOE_CHECK_EQ(ds[59].storage_offset, 1000ull + 59ull * per);
    MOE_CHECK_EQ(ds[0].bytes, per);
}
