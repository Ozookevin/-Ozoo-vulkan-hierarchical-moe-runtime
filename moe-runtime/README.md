# moe-runtime — Vulkan-First Predictive Hierarchical MoE Runtime

Backend-agnostic core of a Mixture-of-Experts inference memory manager and
scheduler. It treats GPU VRAM, host RAM, and NVMe storage as a managed hierarchy
so MoE models larger than VRAM (or VRAM + RAM) can run, with Vulkan as the
primary GPU backend and GGUF / llama.cpp compatibility as a core requirement.

This directory is the experimental runtime subsystem, isolated from llama.cpp's
own sources so vanilla behavior is preserved and the feature stays opt-in
(blueprint sections 58, 66). The full spec is the project blueprint; this README
records what has actually been built.

## Status — Milestone B (expert registry foundation)

Implemented and tested (pure C++17, no GPU / Vulkan dependency):

| Component | Location | Notes |
|---|---|---|
| `ExpertID`, `ExpertMetadata`, `MemoryLocation`, `MemoryTier`, `ResidencyClass`, `ExpertState` | `include/moe/` | blueprint sections 8, 4, 13, 24 |
| GGUF expert discovery (tensor-name seam) | `tensor_names.{h,cpp}` | `blk.{L}.ffn_{gate,up,down}_exps[{.E}].weight` convention |
| `ExpertRegistry` | `expert_registry.{h,cpp}` | authoritative expert index + residency bookkeeping |
| Cache policies — LRU / LFU / Hybrid | `lru/lfu/hybrid_policy.*` | blueprint sections 25–26 |
| `HostExpertCache` (RAM tier) | `host_cache.{h,cpp}` | capacity + policy-driven eviction |
| `RouterHistory` + `TransitionPredictor` | `router_history.*`, `transition_predictor.*` | blueprint sections 27–28 |
| Cost model + device affinity | `cost_model.*`, `device_affinity.*` | blueprint sections 16, 29–31, 40 |
| Metrics / telemetry counters | `metrics.{h,cpp}` | blueprint section 52 |
| Runtime config (YAML subset) | `config.{h,cpp}` | blueprint section 57 |
| Synthetic test harness | `tests/synthetic_experts.h` | blueprint section 54, patterns A–E |

Interfaces declared but deferred to later phases (no fake implementations):
`compute_device.h` (Vulkan impl), `storage_backend.h` (mmap / io_uring),
`transfer_request.h`.

### Loader integration (wired, opt-in)

Expert discovery is now wired into llama.cpp's real model loader:

- `--moe-runtime` (plumbed through `llama_model_params::moe_runtime` →
  `common_params` → CLI args) is the opt-in switch; vanilla behavior is
  unchanged when it is off.
- `src/llama-moe.{h,cpp}` (`llama_moe_build_registry`) iterates the loader's
  populated `weights_map` (name → file offset → bytes → ggml quant type + shape)
  and feeds each tensor through `discover_experts_in_tensor()`. Both routed-expert
  conventions are handled: **packed** 3D tensors (`ffn_{gate,up,down}_exps.weight`
  `[n_embd, ffn, n_expert]`, Qwen-MoE/DeepSeek style — one descriptor per expert
  slice) and **split** tensors (`ffn_*_exps.{E}.weight`, legacy Mixtral style).
  Shared experts (`ffn_*_shexp.weight`) and non-expert tensors are excluded.
- `llama_model_load` populates `llama_model::moe_registry` after
  `load_tensors` when the flag is set, and logs a summary (expert/layer count).

Verified: `llama` builds CPU-only with `moe_runtime` linked; `test_discovery`
pins the discovery contract; and an end-to-end run on a real
Qwen1.5-MoE-A2.7B GGUF reports `1440 routed experts across 24 layers`
(24 layers × 60 experts) and produces byte-identical generated text with and
without `--moe-runtime` (`moe-runtime/scripts/deterministic_test.sh`).

## Build & test

Requires CMake ≥ 3.16 and a C++17 compiler. No Vulkan SDK needed for this layer.

```bash
cmake -S moe-runtime -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

## Roadmap (next, in order)

The blueprint's "Exact Coding Order" (section 66) and first coding prompt
(section 67) drive the sequence. Already done here: fork + branch, core data
structures, registry + discovery, cache policies, predictor, synthetic harness.

1. **Wire GGUF discovery into llama.cpp** — done: `llama_moe_build_registry()`
   feeds real tensor names/offsets/shapes/quant types from the GGUF loader
   through `discover_experts_in_tensor()` at model load, behind `--moe-runtime`.
   Handles packed 3D experts (`ffn_*_exps.weight` [n_embd, ffn, n_expert]),
   legacy per-expert split (`ffn_*_exps.{E}.weight`), and `_shexp` shared
   experts. Verified on Qwen1.5-MoE-A2.7B: **1440 routed experts across 24
   layers**; deterministic test confirms identical output with the flag on/off.
2. **Add router instrumentation** (decode-time selected-expert readback) — next
   step. The registry is the current "tracking" surface; value readback of the
   I32 `selected_experts` tensor was attempted but reverted: marking 24 I32
   graph intermediates as outputs (`ggml_build_forward_expand`) corrupted
   gallocr's buffer allocation (STATUS_HEAP_CORRUPTION, repeating expert IDs
   across layers). A follow-up should read the IDs via a different channel
   (e.g. a dedicated eval callback, or recording from the F32 router `weights`
   tensor that is already a proper graph output), validated against a real MoE
   GGUF model — and, for the full target, a Vulkan SDK build.
3. **Vulkan physical-device enumeration** (Phase 1) + capability reporting.
4. **`ComputeDevice` Vulkan implementation** + static multi-GPU placement
   (Phases 2, 6) — the first major correctness milestone.
5. VRAM pool, persistent expert slots, host cache wiring, storage tier,
   prediction — per sections 14–63.

## Design rules (from the blueprint)

- Prediction may affect performance, **never** model output (section 3.3).
- Never hard-code exactly two GPUs or specific tier counts (sections 3, 60).
- Preserve vanilla llama.cpp behavior unless `--moe-runtime` / `--moe-runtime-config` is passed (section 58).
- GGUF stays the authoritative model format (section 3.2).
