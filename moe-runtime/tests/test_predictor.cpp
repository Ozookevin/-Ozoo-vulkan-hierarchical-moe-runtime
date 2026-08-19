#include "minitest.h"

#include "moe/router_history.h"
#include "moe/transition_predictor.h"

using namespace moe;

MOE_TEST(router_history_ring_capacity) {
    RouterHistory h(3);
    for (uint64_t i = 0; i < 5; ++i) {
        RouterEvent e;
        e.token_index = i;
        e.layer = static_cast<uint32_t>(i % 2);
        e.expert_ids.push_back(static_cast<uint16_t>(i));
        h.record(e);
    }
    MOE_CHECK_EQ(h.size(), size_t(3));
    auto r = h.recent(10);
    MOE_CHECK_EQ(r.size(), size_t(3));
    MOE_CHECK_EQ(r[0].token_index, 2u);  // oldest retained
    MOE_CHECK_EQ(r[2].token_index, 4u);  // newest
}

MOE_TEST(router_history_most_recent_layer) {
    RouterHistory h(10);
    RouterEvent a; a.layer = 0; a.token_index = 1; a.expert_ids = {3}; h.record(a);
    RouterEvent b; b.layer = 1; b.token_index = 2; b.expert_ids = {9}; h.record(b);
    RouterEvent c; c.layer = 0; c.token_index = 3; c.expert_ids = {5}; h.record(c);

    auto m = h.most_recent(0);
    MOE_CHECK(m.has_value());
    MOE_CHECK_EQ(m->token_index, 3u);
    MOE_CHECK_EQ(m->expert_ids[0], uint16_t(5));
}

MOE_TEST(transition_predictor_learns_next_layer) {
    TransitionPredictor pred(2, 0.0);
    // Train a strong transition: layer 0 -> E1, layer 1 -> E5 (mostly), E6 (rarely).
    for (int i = 0; i < 50; ++i) {
        pred.observe(0, {1}, {});
        pred.observe(1, {5}, {});
    }
    for (int i = 0; i < 10; ++i) {
        pred.observe(0, {1}, {});
        pred.observe(1, {6}, {});
    }
    pred.observe(0, {1}, {});  // current pattern = layer 0 selecting E1

    auto r = pred.predict(1);
    MOE_CHECK(!r.empty());
    MOE_CHECK_EQ(r[0].id, (ExpertID{1, 5}));
    MOE_CHECK(r[0].confidence > 0.5);
    MOE_CHECK_EQ(r.size(), size_t(2));  // top_k = 2
    MOE_CHECK_EQ(r[1].id, (ExpertID{1, 6}));
}

MOE_TEST(predictor_global_fallback) {
    TransitionPredictor pred(1, 0.0);
    for (int i = 0; i < 20; ++i) pred.observe(2, {7}, {});
    pred.observe(0, {1}, {});  // last layer 0, so predicting layer 2 uses global only

    auto r = pred.predict(2);
    MOE_CHECK(!r.empty());
    MOE_CHECK_EQ(r[0].id, (ExpertID{2, 7}));
}

MOE_TEST(predictor_interface_uses_history) {
    TransitionPredictor pred(1, 0.0);
    for (int i = 0; i < 30; ++i) {
        pred.observe(0, {4}, {});
        pred.observe(1, {2}, {});
    }
    RouterHistory history(10);
    RouterEvent ev;
    ev.layer = 0;
    ev.token_index = 100;
    ev.expert_ids = {4};
    history.record(ev);

    auto r = pred.predict(history, 1);
    MOE_CHECK(!r.empty());
    MOE_CHECK_EQ(r[0].id, (ExpertID{1, 2}));
}

MOE_TEST(predictor_empty_without_data) {
    TransitionPredictor pred(1, 0.0);
    auto r = pred.predict(0);
    MOE_CHECK(r.empty());
}
