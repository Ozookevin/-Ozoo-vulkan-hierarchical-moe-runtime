#include "moe/router_observer.h"

namespace moe {

RouterObserver::RouterObserver(size_t history_capacity, size_t predictor_top_k,
                               const std::string & trace_path)
    : history_(history_capacity), predictor_(predictor_top_k), trace_(trace_path) {}

void RouterObserver::record(uint32_t layer, const std::vector<uint16_t> & experts,
                            const std::vector<float> & scores) {
    if (experts.empty()) {
        return;
    }
    RouterEvent event;
    event.token_index = events_++;
    event.layer = layer;
    event.expert_ids = experts;
    event.router_scores = scores;
    history_.record(event);
    predictor_.observe(layer, experts, scores);
    trace_.record(event.token_index, layer, experts, scores);
}

} // namespace moe
