#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
namespace moe {
class TraceRecorder {
public:
    explicit TraceRecorder(const std::string & path);
    ~TraceRecorder();
    void record(uint64_t token, uint32_t layer, const std::vector<uint16_t> & experts,
                const std::vector<float> & scores);
private:
    void * file_ = nullptr;
    std::mutex mutex_;
};
}
