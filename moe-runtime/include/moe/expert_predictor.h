#pragma once

#include "moe/expert_id.h"
#include "moe/router_history.h"

#include <cstdint>
#include <vector>

namespace moe {

struct ExpertPrediction {
    ExpertID id;
    double confidence = 0.0;  // 0..1
};

// Predicts which experts are likely needed next (blueprint sections 28-30, 64).
// Prediction only drives prefetch; the MoE router stays authoritative. A wrong
// prediction may cost latency but must never change model output.
class ExpertPredictor {
public:
    virtual ~ExpertPredictor() = default;
    virtual const char * name() const = 0;

    // Predict experts likely to be selected at `target_layer`, given history.
    virtual std::vector<ExpertPrediction> predict(
        const RouterHistory & history, uint32_t target_layer) = 0;
};

} // namespace moe
