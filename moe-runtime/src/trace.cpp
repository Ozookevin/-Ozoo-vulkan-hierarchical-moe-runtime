#include "moe/trace.h"
#include <cstdio>
namespace moe {
TraceRecorder::TraceRecorder(const std::string & path) {
    if (!path.empty()) {
        FILE * out = nullptr;
#ifdef _WIN32
        if (fopen_s(&out, path.c_str(), "ab") == 0) file_ = out;
#else
        out = std::fopen(path.c_str(), "ab");
        file_ = out;
#endif
    }
}
TraceRecorder::~TraceRecorder() { if (file_) std::fclose(static_cast<FILE *>(file_)); }
void TraceRecorder::record(uint64_t token, uint32_t layer, const std::vector<uint16_t> & experts, const std::vector<float> & scores) {
    if (!file_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    FILE * out = static_cast<FILE *>(file_);
    std::fprintf(out, "{\"token\":%llu,\"layer\":%u,\"experts\":[", (unsigned long long) token, layer);
    for (size_t i = 0; i < experts.size(); ++i) std::fprintf(out, "%s%u", i ? "," : "", (unsigned) experts[i]);
    std::fputs("]", out);
    if (!scores.empty()) {
        std::fputs(",\"scores\":[", out);
        for (size_t i = 0; i < scores.size(); ++i) std::fprintf(out, "%s%.9g", i ? "," : "", (double) scores[i]);
        std::fputc(']', out);
    }
    std::fputs("}\n", out); std::fflush(out);
}
}
