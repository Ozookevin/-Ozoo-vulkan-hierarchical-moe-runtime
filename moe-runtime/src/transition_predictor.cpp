#include "moe/transition_predictor.h"

#include <algorithm>
#include <utility>

namespace moe {

TransitionPredictor::TransitionPredictor(size_t top_k, double mix_global)
    : top_k_(top_k ? top_k : 1), mix_global_(mix_global) {}

void TransitionPredictor::clear() {
    global_.clear();
    trans_.clear();
    have_last_ = false;
}

void TransitionPredictor::observe(uint32_t layer, const std::vector<uint16_t> & experts,
                                  const std::vector<float> & scores) {
    if (experts.empty()) return;

    auto weight = [&](size_t i) -> double {
        return (i < scores.size() && scores[i] > 0.0f) ? static_cast<double>(scores[i]) : 1.0;
    };

    // Per-layer global frequencies.
    auto & g = global_[layer];
    for (size_t i = 0; i < experts.size(); ++i) {
        g[experts[i]] += weight(i);
    }

    // One-layer-ahead transitions from the previous layer's selection.
    if (have_last_ && last_layer_ + 1 == layer) {
        for (uint16_t pe : last_experts_) {
            auto & t = trans_[{last_layer_, pe}];
            for (size_t i = 0; i < experts.size(); ++i) {
                t[experts[i]] += weight(i);
            }
        }
    }

    last_layer_ = layer;
    last_experts_ = experts;
    last_scores_ = scores;
    have_last_ = true;
}

std::vector<ExpertPrediction> TransitionPredictor::predict(
    const RouterHistory & history, uint32_t target_layer) {
    auto prev = history.most_recent(target_layer - 1);
    if (!prev.has_value()) {
        return predict_impl(target_layer, 0, {}, {});
    }
    return predict_impl(target_layer, prev->layer, prev->expert_ids, prev->router_scores);
}

std::vector<ExpertPrediction> TransitionPredictor::predict(uint32_t target_layer) {
    if (have_last_ && last_layer_ + 1 == target_layer) {
        return predict_impl(target_layer, last_layer_, last_experts_, last_scores_);
    }
    return predict_impl(target_layer, 0, {}, {});
}

std::vector<ExpertPrediction> TransitionPredictor::predict_impl(
    uint32_t target_layer,
    uint32_t prev_layer,
    const std::vector<uint16_t> & prev_experts,
    const std::vector<float> & prev_scores) {
    CountMap accum;
    double trans_weight = 0.0;

    // Aggregate transition evidence from each expert in the current pattern.
    if (!prev_experts.empty()) {
        for (size_t i = 0; i < prev_experts.size(); ++i) {
            uint16_t pe = prev_experts[i];
            auto it = trans_.find({prev_layer, pe});
            if (it == trans_.end()) continue;
            double pw = (i < prev_scores.size() && prev_scores[i] > 0.0f)
                        ? static_cast<double>(prev_scores[i]) : 1.0;
            for (const auto & kv : it->second) {
                accum[kv.first] += pw * kv.second;
                trans_weight += pw * kv.second;
            }
        }
    }

    // Global fallback for the target layer.
    auto git = global_.find(target_layer);
    double global_weight = 0.0;
    if (git != global_.end()) {
        for (const auto & kv : git->second) global_weight += kv.second;
    }

    CountMap blended;
    if (trans_weight > 0.0 && git != global_.end() && global_weight > 0.0) {
        for (const auto & kv : accum) blended[kv.first] += (1.0 - mix_global_) * (kv.second / trans_weight);
        for (const auto & kv : git->second) blended[kv.first] += mix_global_ * (kv.second / global_weight);
    } else if (trans_weight > 0.0) {
        for (const auto & kv : accum) blended[kv.first] = kv.second / trans_weight;
    } else if (git != global_.end() && global_weight > 0.0) {
        for (const auto & kv : git->second) blended[kv.first] = kv.second / global_weight;
    } else {
        return {};
    }

    std::vector<std::pair<uint16_t, double>> ranked;
    ranked.reserve(blended.size());
    for (const auto & kv : blended) ranked.emplace_back(kv.first, kv.second);
    std::sort(ranked.begin(), ranked.end(),
              [](const auto & a, const auto & b) { return a.second > b.second; });

    std::vector<ExpertPrediction> out;
    out.reserve(std::min<size_t>(top_k_, ranked.size()));
    for (size_t i = 0; i < ranked.size() && i < top_k_; ++i) {
        out.push_back({{target_layer, ranked[i].first}, ranked[i].second});
    }
    return out;
}

} // namespace moe
