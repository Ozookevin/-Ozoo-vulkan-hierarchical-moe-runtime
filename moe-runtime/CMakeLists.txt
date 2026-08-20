cmake_minimum_required(VERSION 3.16)
project(moe_runtime VERSION 0.1.0 LANGUAGES CXX)

# Standalone library. Build it on its own with:
#   cmake -S moe-runtime -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release
#   ctest --test-dir build -C Release --output-on-failure
#
# Or fold it into llama.cpp later via add_subdirectory(moe-runtime).

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/W3 /utf-8)
else()
  add_compile_options(-Wall -Wextra)
endif()

add_library(moe_runtime STATIC
  src/tensor_names.cpp
  src/expert_registry.cpp
  src/lru_policy.cpp
  src/lfu_policy.cpp
  src/hybrid_policy.cpp
  src/host_cache.cpp
  src/router_history.cpp
  src/router_observer.cpp
  src/trace.cpp
  src/transition_predictor.cpp
  src/cost_model.cpp
  src/device_affinity.cpp
  src/metrics.cpp
  src/config.cpp
  src/mmap_storage.cpp
  src/gpu_cache.cpp
  src/runtime.cpp
)
target_include_directories(moe_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(moe_runtime PUBLIC cxx_std_17)

option(MOE_BUILD_TESTS "Build moe-runtime unit tests" ON)
if(MOE_BUILD_TESTS)
  enable_testing()
  set(MOE_TESTS test_registry test_cache test_predictor test_cost_model test_config test_discovery test_runtime_storage test_runtime_controller test_router_observer)
  foreach(t ${MOE_TESTS})
    add_executable(${t} tests/${t}.cpp tests/test_main.cpp)
    target_link_libraries(${t} PRIVATE moe_runtime)
    target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
endif()
