#pragma once

#include "moe/metrics.h"
#include "moe/router_history.h"
#include "moe/transition_predictor.h"
#include "moe/trace.h"

#include <cstdint>
#include <vector>

namespace moe {

class RouterObserver {
public:
    explicit RouterObserver(size_t history_capacity = 4096, size_t predictor_top_k = 2,
                            const std::string & trace_path = {});

    void record(uint32_t layer, const std::vector<uint16_t> & experts,
                const std::vector<float> & scores = {});

    const RouterHistory & history() const { return history_; }
    const TransitionPredictor & predictor() const { return predictor_; }
    TransitionPredictor & predictor() { return predictor_; }
    const Metrics & metrics() const { return metrics_; }
    uint64_t events() const { return events_; }

private:
    RouterHistory history_;
    TransitionPredictor predictor_;
    Metrics metrics_;
    TraceRecorder trace_;
    uint64_t events_ = 0;
};

} // namespace moe
