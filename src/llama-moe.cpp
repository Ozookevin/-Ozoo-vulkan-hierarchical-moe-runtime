#include "llama-moe.h"

#include "llama-model-loader.h"
#include "moe/tensor_names.h"

#include "ggml.h"

#include <cstdint>

std::unique_ptr<moe::ExpertRegistry> llama_moe_build_registry(const llama_model_loader & ml) {
    auto registry = std::make_unique<moe::ExpertRegistry>();

    // weights_map is populated during load_all_data: every tensor in the GGUF
    // maps its name to { file offset, ggml_tensor* (type + shape) }.
    for (const auto & kv : ml.weights_map) {
        const std::string & name   = kv.first;
        const auto &        weight = kv.second;

        const ggml_tensor * t = weight.tensor;
        const uint64_t nbytes  = static_cast<uint64_t>(ggml_nbytes(t));
        const int32_t  type    = static_cast<int32_t>(t->type);

        const auto descs = moe::discover_experts_in_tensor(
            name, weight.offs, nbytes, t->ne, ggml_n_dims(t), type);

        for (const auto & d : descs) {
            registry->add_expert(d);
        }
    }

    return registry;
}
