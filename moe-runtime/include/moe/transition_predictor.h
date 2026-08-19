#pragma once

#include "moe/expert_predictor.h"

#include <cstdint>
#include <map>
#include <vector>

namespace moe {

// P(next expert | current expert pattern) via transition counts (blueprint 28).
// Maintains two learned tables:
//   global_[layer][expert]                              — how often each expert
//                                                         is selected per layer
//   trans_[{prev_layer, prev_expert}][next_expert]      — one-layer-ahead
//                                                         transitions
// predict() blends the transition distribution (weighted by the current
// selection's router scores) with the global fallback, and returns top-k.
class TransitionPredictor : public ExpertPredictor {
public:
    explicit TransitionPredictor(size_t top_k = 2, double mix_global = 0.2);

    const char * name() const override { return "transition"; }

    // Feed one router decision into the learned tables.
    void observe(uint32_t layer, const std::vector<uint16_t> & experts,
                 const std::vector<float> & scores);

    // Interface form: uses the passed history to find the current pattern.
    std::vector<ExpertPrediction> predict(
        const RouterHistory & history, uint32_t target_layer) override;

    // Convenience: predict using internal state (the last observe()d selection
    // is treated as the current layer's pattern).
    std::vector<ExpertPrediction> predict(uint32_t target_layer);

    size_t table_size() const { return trans_.size(); }
    void clear();

private:
    using CountMap = std::map<uint16_t, double>;

    std::vector<ExpertPrediction> predict_impl(
        uint32_t target_layer,
        uint32_t prev_layer,
        const std::vector<uint16_t> & prev_experts,
        const std::vector<float> & prev_scores);

    size_t top_k_;
    double mix_global_;

    std::map<uint32_t, CountMap> global_;                 // layer -> expert -> count
    std::map<std::pair<uint32_t, uint16_t>, CountMap> trans_;  // (prev_layer, prev_expert) -> next expert -> count

    uint32_t last_layer_ = 0;
    std::vector<uint16_t> last_experts_;
    std::vector<float> last_scores_;
    bool have_last_ = false;
};

} // namespace moe
