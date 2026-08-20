#include "moe/config.h"

#include <cstdlib>
#include <sstream>
#include <vector>

namespace moe {

RuntimeConfig Config::defaults() { return RuntimeConfig{}; }

namespace {

std::string trim(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r");
    return s.substr(b, e - b + 1);
}

bool parse_bool(const std::string & s, bool & out) {
    if (s == "true"  || s == "True"  || s == "TRUE"  || s == "1") { out = true;  return true; }
    if (s == "false" || s == "False" || s == "FALSE" || s == "0") { out = false; return true; }
    return false;
}

bool parse_u64(const std::string & s, uint64_t & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_int(const std::string & s, int & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = static_cast<int>(v);
    return true;
}

} // namespace

bool Config::load(const std::string & text, RuntimeConfig & out, std::string & error) const {
    std::istringstream in(text);
    std::string line;
    int line_no = 0;

    std::vector<std::string> path;  // map-section stack
    DeviceOverride cur_override;
    bool has_override = false;

    auto flush_override = [&]() {
        if (has_override) out.moe.devices.overrides.push_back(cur_override);
        cur_override = DeviceOverride{};
        has_override = false;
    };

    auto apply_scalar = [&](const std::string & key, const std::string & value) -> bool {
        std::string full;
        for (const auto & p : path) { full += p; full += '.'; }
        full += key;

        if (full == "runtime.backend") { out.backend = value; return true; }
        if (full == "moe.enabled") {
            bool b; if (!parse_bool(value, b)) { error = "invalid bool: " + full; return false; }
            out.moe.enabled = b; return true;
        }
        if (full == "moe.scheduler.policy") { out.moe.scheduler.policy = value; return true; }
        if (full == "moe.predictor.type") { out.moe.predictor.type = value; return true; }
        if (full == "moe.predictor.top_k") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.predictor.top_k = v; return true;
        }
        if (full == "moe.predictor.lookahead_layers") {
            int v; if (!parse_int(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.predictor.lookahead_layers = v; return true;
        }
        if (full == "moe.predictor.max_queue_depth") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.predictor.max_queue_depth = v; return true;
        }
        if (full == "moe.predictor.max_age_events") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.predictor.max_age_events = v; return true;
        }
        if (full == "moe.cache.policy") { out.moe.cache.policy = value; return true; }
        if (full == "moe.cache.slots_per_layer") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.cache.slots_per_layer = v; return true;
        }
        if (full == "moe.devices.auto_discover") {
            bool b; if (!parse_bool(value, b)) { error = "invalid bool: " + full; return false; }
            out.moe.devices.auto_discover = b; return true;
        }
        if (full == "moe.host_cache.max_gb") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid int: " + full; return false; }
            out.moe.host_cache.max_gb = v; return true;
        }
        if (full == "moe.storage.backend") { out.moe.storage.backend = value; return true; }
        if (full == "moe.storage.path") { out.moe.storage.path = value; return true; }
        if (full == "moe.telemetry.enabled") {
            bool b; if (!parse_bool(value, b)) { error = "invalid bool: " + full; return false; }
            out.moe.telemetry.enabled = b; return true;
        }
        if (full == "moe.telemetry.trace_path") { out.moe.telemetry.trace_path = value; return true; }
        return true;  // unknown key: ignore
    };

    auto apply_override_field = [&](const std::string & key, const std::string & value) -> bool {
        has_override = true;
        if (key == "id") {
            int v; if (!parse_int(value, v)) { error = "invalid override id"; return false; }
            cur_override.id = v;
        } else if (key == "role") {
            cur_override.role = value;
        } else if (key == "reserve_vram_mb") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid reserve_vram_mb"; return false; }
            cur_override.reserve_vram_mb = v;
        } else if (key == "expert_weight") {
            uint64_t v; if (!parse_u64(value, v)) { error = "invalid expert_weight"; return false; }
            cur_override.expert_weight = v;
        }
        return true;  // unknown override field: ignore
    };

    size_t list_item_indent = 0;
    bool in_list_item = false;

    while (std::getline(in, line)) {
        ++line_no;
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;

        size_t indent = line.find_first_not_of(' ');
        if (indent == std::string::npos) indent = 0;

        const bool dash = (t[0] == '-');
        std::string body = dash ? trim(t.substr(1)) : t;

        if (dash) {
            flush_override();
            if (path.empty() || path.back() != "overrides") {
                error = "unexpected list item at line " + std::to_string(line_no);
                return false;
            }
            list_item_indent = indent;
            in_list_item = true;
        } else if (in_list_item && indent > list_item_indent &&
                   !path.empty() && path.back() == "overrides") {
            // Continuation field of the current list item.
        } else {
            if (in_list_item) flush_override();
            in_list_item = false;
            const size_t depth = indent / 2;
            if (path.size() > depth) path.resize(depth);
        }

        if (body.empty()) continue;

        const auto colon = body.find(':');
        if (colon == std::string::npos) {
            error = "expected 'key: value' at line " + std::to_string(line_no);
            return false;
        }
        const std::string key = trim(body.substr(0, colon));
        const std::string value = trim(body.substr(colon + 1));

        if (in_list_item) {
            if (!apply_override_field(key, value)) {
                error = "line " + std::to_string(line_no) + ": " + error;
                return false;
            }
            continue;
        }

        if (value.empty()) {
            path.push_back(key);
        } else {
            if (!apply_scalar(key, value)) {
                error = "line " + std::to_string(line_no) + ": " + error;
                return false;
            }
        }
    }

    flush_override();
    return true;
}

} // namespace moe
