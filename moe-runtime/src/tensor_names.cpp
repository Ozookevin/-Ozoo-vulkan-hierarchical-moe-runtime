#include "moe/tensor_names.h"

#include <cstdlib>
#include <vector>

namespace moe {

namespace {

std::vector<std::string> split_dots(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '.') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

bool parse_u32(const std::string & s, uint32_t & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = static_cast<uint32_t>(v);
    return true;
}

} // namespace

ParsedExpertName parse_moe_tensor_name(const std::string & name) {
    ParsedExpertName r;
    const auto parts = split_dots(name);

    // Routed-split:   blk . L . ffn_*_exps . E . weight   (5 parts)
    // Routed-packed:  blk . L . ffn_*_exps . weight       (4 parts)
    // Shared:         blk . L . ffn_*_shexp . weight      (4 parts)
    if (parts.size() < 4 || parts[0] != "blk") return r;

    uint32_t layer = 0;
    if (!parse_u32(parts[1], layer)) return r;
    r.layer = layer;

    const std::string & t = parts[2];
    if      (t == "ffn_gate_exps" || t == "ffn_gate_shexp") r.kind = "gate";
    else if (t == "ffn_up_exps"   || t == "ffn_up_shexp")   r.kind = "up";
    else if (t == "ffn_down_exps" || t == "ffn_down_shexp") r.kind = "down";
    else return r;  // NONE (router, attention, norms, embeddings, ...)

    const bool shexp = (t.find("shexp") != std::string::npos);
    if (shexp) {
        r.cls = ParsedExpertName::Class::SHARED;
        return r;
    }

    if (parts[3] == "weight") {
        r.cls = ParsedExpertName::Class::ROUTED_PACKED;
        return r;
    }

    if (parts.size() < 5 || parts[4] != "weight") return r;  // NONE

    uint32_t e = 0;
    if (!parse_u32(parts[3], e)) return r;
    r.cls = ParsedExpertName::Class::ROUTED_SPLIT;
    r.expert = e;
    return r;
}

std::vector<ExpertTensorDescriptor> discover_experts_in_tensor(
    const std::string & name,
    uint64_t storage_offset,
    uint64_t nbytes,
    const int64_t ne[4],
    int n_dims,
    int32_t ggml_type) {
    std::vector<ExpertTensorDescriptor> out;
    const ParsedExpertName p = parse_moe_tensor_name(name);

    if (p.cls == ParsedExpertName::Class::NONE ||
        p.cls == ParsedExpertName::Class::SHARED) {
        return out;  // shared experts are permanent; not routed/cacheable
    }

    auto make = [&](uint32_t expert, uint64_t offset, uint64_t bytes) {
        ExpertTensorDescriptor d;
        d.id = {p.layer, expert};
        d.tensor_name = name;
        d.storage_offset = offset;
        d.bytes = bytes;
        d.ggml_type = ggml_type;
        d.is_shared = false;
        d.kind = p.kind;
        return d;
    };

    if (p.cls == ParsedExpertName::Class::ROUTED_SPLIT) {
        out.push_back(make(p.expert, storage_offset, nbytes));
        return out;
    }

    // ROUTED_PACKED: 3D tensor [ne0, ne1, n_expert] -> one descriptor per expert.
    if (n_dims < 3) return out;  // 2D "ffn_*_exps.weight" with no expert dim
    const int64_t n_expert = ne[2];
    if (n_expert <= 0 || n_expert > (1 << 20)) return out;

    const uint64_t expert_bytes = nbytes / static_cast<uint64_t>(n_expert);
    out.reserve(static_cast<size_t>(n_expert));
    for (int64_t e = 0; e < n_expert; ++e) {
        out.push_back(make(static_cast<uint32_t>(e),
                           storage_offset + static_cast<uint64_t>(e) * expert_bytes,
                           expert_bytes));
    }
    return out;
}

} // namespace moe
