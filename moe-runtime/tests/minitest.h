#pragma once

// Minimal dependency-free test framework. Each test executable links its own
// test_*.cpp plus a shared test_main.cpp; tests self-register via static
// initializers (the object file is linked directly, so they always run).

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_test {

struct TestCase {
    const char * name;
    std::function<void()> fn;
};

inline std::vector<TestCase> & registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Registrar {
    Registrar(const char * name, std::function<void()> fn) {
        registry().push_back(TestCase{name, std::move(fn)});
    }
};

[[noreturn]] inline void fail(const char * file, int line, const std::string & msg) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + "  " + msg);
}

} // namespace moe_test

#define MOE_TEST(name)                                                     \
    static void moe_test_##name();                                         \
    static ::moe_test::Registrar moe_reg_##name(#name, &moe_test_##name);  \
    static void moe_test_##name()

#define MOE_CHECK(cond)                                                    \
    do { if (!(cond)) ::moe_test::fail(__FILE__, __LINE__, "CHECK failed: " #cond); } while (0)

#define MOE_CHECK_EQ(a, b)                                                 \
    do {                                                                   \
        const auto va_ = (a); const auto vb_ = (b);                        \
        if (!(va_ == vb_)) {                                              \
            std::ostringstream oss_;                                       \
            oss_ << "CHECK_EQ failed: " #a " == " #b "  (" << va_ << " vs " << vb_ << ")"; \
            ::moe_test::fail(__FILE__, __LINE__, oss_.str());              \
        }                                                                  \
    } while (0)

#define MOE_CHECK_NEAR(a, b, eps)                                          \
    do {                                                                   \
        const double va_ = (a), vb_ = (b);                                 \
        if (std::fabs(va_ - vb_) > (eps)) {                                \
            std::ostringstream oss_;                                       \
            oss_ << "CHECK_NEAR failed: " << va_ << " vs " << vb_;        \
            ::moe_test::fail(__FILE__, __LINE__, oss_.str());              \
        }                                                                  \
    } while (0)
