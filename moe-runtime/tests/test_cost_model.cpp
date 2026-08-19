#include "minitest.h"

#include "moe/cost_model.h"
#include "moe/device_affinity.h"

using namespace moe;

MOE_TEST(transfer_time_is_linear) {
    // 1e9 bytes (decimal GB) at 8 Gbps = 1.0 second = 1000 ms.
    const double t = cost_model::transfer_ms(1000000000ull, 8.0, 0.0);
    MOE_CHECK_NEAR(t, 1000.0, 1.0);
}

MOE_TEST(transfer_time_includes_fixed_latency) {
    const double t = cost_model::transfer_ms(0ull, 8.0, 0.5);
    MOE_CHECK_NEAR(t, 0.5, 1e-6);
}

MOE_TEST(transfer_time_unbounded_when_no_bandwidth) {
    const double t = cost_model::transfer_ms(1024ull, 0.0, 0.0);
    MOE_CHECK(t > 1e11);
}

MOE_TEST(prefer_move_for_small_weights) {
    // 1 MiB expert at 10 Gbps: ~0.84ms transfer + 2ms compute < 5ms local.
    auto local = cost_model::cost_local(0.0, 5.0);
    auto moved = cost_model::cost_move(1ull << 20, 10.0, 0.05, 0.0, 2.0);
    MOE_CHECK(cost_model::prefer_move(local, moved));
}

MOE_TEST(no_move_when_weights_huge) {
    // 1 GiB expert at 10 Gbps: ~859ms transfer, far more than 5ms local compute.
    auto local = cost_model::cost_local(0.0, 5.0);
    auto moved = cost_model::cost_move(1ull << 30, 10.0, 0.05, 0.0, 5.0);
    MOE_CHECK(!cost_model::prefer_move(local, moved));
}

MOE_TEST(affinity_ema_smoothing) {
    AffinityTracker a(0.5);
    a.record({0, 1}, 0, 10.0);
    a.record({0, 1}, 0, 20.0);  // 0.5*20 + 0.5*10 = 15
    MOE_CHECK_NEAR(a.expected_compute_ms({0, 1}, 0), 15.0, 1e-6);
    MOE_CHECK(a.has({0, 1}, 0));
    MOE_CHECK(!a.has({0, 1}, 1));
}

MOE_TEST(affinity_best_device) {
    AffinityTracker a(0.5);
    a.record({0, 1}, 0, 10.0);
    a.record({0, 1}, 1, 5.0);
    MOE_CHECK_EQ(a.best_device({0, 1}), 1);
    MOE_CHECK_EQ(a.best_device({9, 9}), -1);  // unknown expert
}
