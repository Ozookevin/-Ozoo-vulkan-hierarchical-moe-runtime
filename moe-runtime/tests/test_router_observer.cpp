#include "minitest.h"

#include "moe/router_observer.h"

#include <cstdio>
#include <fstream>
#include <string>

MOE_TEST(router_observer_records_and_learns) {
    moe::RouterObserver observer(8);
    observer.record(0, {1, 2});
    observer.record(1, {2, 3});

    MOE_CHECK_EQ(observer.events(), 2u);
    MOE_CHECK_EQ(observer.history().size(), size_t(2));
    auto recent = observer.history().recent(2);
    MOE_CHECK_EQ(recent.size(), size_t(2));
    MOE_CHECK(recent[0].layer == 0 && recent[0].expert_ids[0] == 1);
    MOE_CHECK(observer.predictor().table_size() > 0);
}

MOE_TEST(router_observer_writes_jsonl_trace) {
    const std::string path = "moe_runtime_router_trace_test.jsonl";
    std::remove(path.c_str());
    {
        moe::RouterObserver observer(8, 2, path);
        observer.record(3, {7, 9}, {0.75f, 0.25f});
    }
    std::ifstream input(path);
    std::string line;
    std::getline(input, line);
    MOE_CHECK(line.find("\"token\":0") != std::string::npos);
    MOE_CHECK(line.find("\"layer\":3") != std::string::npos);
    MOE_CHECK(line.find("\"experts\":[7,9]") != std::string::npos);
    MOE_CHECK(line.find("\"scores\":[") != std::string::npos);
    input.close();
    std::remove(path.c_str());
}
