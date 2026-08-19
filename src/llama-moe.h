#pragma once

// Integration between the experimental hierarchical MoE runtime (moe-runtime/)
// and the llama.cpp model loader. The loader exposes a fully-populated tensor
// map (name -> file offset -> bytes -> quant type); this module discovers the
// routed MoE experts from that map and builds the authoritative ExpertRegistry.
//
// The feature is strictly opt-in (llama_model_params::moe_runtime); vanilla
// llama.cpp behavior is unchanged when the flag is off.

#include "moe/expert_registry.h"

#include <memory>

struct llama_model_loader;

// Build the expert registry from a fully-loaded model loader's tensor map.
// Returns a registry (possibly empty) containing every routed MoE expert with
// its layer, expert index, constituent tensors, byte size, GGUF offset, and
// quant type. Shared experts and non-expert tensors are excluded.
std::unique_ptr<moe::ExpertRegistry> llama_moe_build_registry(const llama_model_loader & ml);
