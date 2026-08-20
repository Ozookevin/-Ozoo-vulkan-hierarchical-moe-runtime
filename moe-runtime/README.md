# moe-runtime — Vulkan-First Predictive Hierarchical MoE Runtime

Backend-agnostic core of a Mixture-of-Experts inference memory manager and
scheduler. It treats GPU VRAM, host RAM, and NVMe storage as a managed hierarchy
so MoE models larger than VRAM (or VRAM + RAM) can run, with Vulkan as the
primary GPU backend and GGUF / llama.cpp compatibility as a core requirement.

This directory is the experimental runtime subsystem, isolated from llama.cpp's
own sources so vanilla behavior is preserved and the feature stays opt-in
(blueprint sections 58, 66). The full spec is the project blueprint; this README
records what has actually been built.

## Status — Milestones A–J (predictive tiering and secondary-GPU compute)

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
| mmap storage tier | `mmap_storage.{h,cpp}` | bounded read-only GGUF-backed storage views |
| persistent GPU slot metadata | `gpu_cache.{h,cpp}` | emergency reserve, pinned/executing protection, policy eviction |
| runtime placement control plane | `runtime.{h,cpp}` | GPU → host → storage decision seam and metrics |
| decode-time router observer | `router_observer.{h,cpp}` + `src/llama-context.cpp` | supported scheduler callback; caller callbacks are preserved |
| persistent Vulkan expert cache | `src/llama-context.cpp`, `src/llama-graph.cpp` | per-device pools, bounded slots/layer, protected LRU eviction, host→GPU uploads, compact ID remap |
| asynchronous predictive prefetch | `runtime.{h,cpp}` | bounded worker queue, age/depth controls, cancellation, useful/wasted accounting, queue/storage timing |
| same-layer multi-GPU execution | `src/llama-context.cpp`, `src/llama-graph.cpp` | deterministic top-k partitioning, per-device weights, stable expert affinity, real Vulkan compute on each selected GPU |
| native Tinker GUI | `tools/moe-tinker/tinker.py` | Vulkan discovery, placement/cache/predictor settings, auto-tuning, logs, OpenAI endpoint and local chat |
| Synthetic test harness | `tests/synthetic_experts.h` | blueprint section 54, patterns A–E |

The placement control plane is attached to the real llama context and router
events drive actual decode-time Vulkan cache placement. Host-resident packed
gate/up/down expert slices are copied into bounded persistent Vulkan slots; a
post-router graph barrier preserves the authoritative router weights while a
scheduled CPU remap supplies compact slot IDs to `mul_mat_id`. Prefill remains
on llama.cpp's stock path. Cache size is configured with
`moe.cache.slots_per_layer` (`0` selects an automatic bounded cache sized from
the model's routed top-k; use a positive value for an explicit slot count).

CPU-mapped GGUF experts begin storage-authoritative, enter the configured
bounded host-RAM cache on first router use, and return to the mmap/SSD tier when
host LRU evicts them. Persistent cache pools can split the selected experts
from one layer across multiple Vulkan devices. Relative `expert_weight`
settings control each device's top-k work share, while stable affinity prefers
an already-resident copy. Predictor output is consumed by a bounded
asynchronous page-prefetch worker; stale or superseded work is cancelled and
never changes router output.

### Loader integration (wired, opt-in)

Expert discovery is now wired into llama.cpp's real model loader:

- `--moe-runtime` (plumbed through `llama_model_params::moe_runtime` →
  `common_params` → CLI args) is the opt-in switch; vanilla behavior is
  unchanged when it is off.
- `--moe-config FNAME` loads the runtime YAML and enables the runtime. The
  tinker GUI generates this file and exposes cache, host, storage, predictor,
  device-role, reserve, and telemetry settings.
- `src/llama-moe.{h,cpp}` (`llama_moe_build_registry`) iterates the loader's
  populated `weights_map` (name → file offset → bytes → ggml quant type + shape)
  and feeds each tensor through `discover_experts_in_tensor()`. Both routed-expert
  conventions are handled: **packed** 3D tensors (`ffn_{gate,up,down}_exps.weight`
  `[n_embd, ffn, n_expert]`, Qwen-MoE/DeepSeek style — one descriptor per expert
  slice) and **split** tensors (`ffn_*_exps.{E}.weight`, legacy Mixtral style).
  Shared experts (`ffn_*_shexp.weight`) and non-expert tensors are excluded.
- `llama_model_load` populates `llama_model::moe_registry` after
  `load_tensors` when the flag is set, and logs a summary (expert/layer count).

Verified on a real Qwen1.5-MoE-A2.7B GGUF: 1440 routed experts across 24
layers; dual-GPU Vulkan CLI and server inference; OpenAI-compatible chat;
Prometheus router/cache/transfer metrics; and exact generated-output agreement
between compact 8/16/32-slot caches and a 60-slot identity cache across
multiple deterministic prompts. The standalone runtime suite has 9 tests.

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
2. **Router instrumentation** — done through the supported scheduler eval
   callback; real selected experts train the transition predictor and update
   telemetry without marking graph intermediates as outputs.
3. **Vulkan device enumeration and multi-GPU resident execution** — done via
   llama.cpp backend devices and configurable ordered device/split settings.
4. **Decode-time persistent cache** — done for packed host-resident experts,
   including per-device pools that follow the configured layer split, compact
   remap, guarded LRU, and bounded mmap/SSD → RAM → Vulkan transitions.
5. **Predictive async prefetch** — done, including bounded queueing,
   cancellation, age limits, useful/wasted counts and storage timing.
6. **Per-expert multi-GPU placement** — done for the eligible packed,
   separate-gate/up SILU decode path; unsupported graph variants safely retain
   llama.cpp's stock execution path.
7. **Next:** complete adaptive reserve/thrash/phase tuning, trace export,
   fault-injection coverage, and oversized-model acceptance testing.

## Design rules (from the blueprint)

- Prediction may affect performance, **never** model output (section 3.3).
- Never hard-code exactly two GPUs or specific tier counts (sections 3, 60).
- Preserve vanilla llama.cpp behavior unless `--moe-runtime` / `--moe-runtime-config` is passed (section 58).
- GGUF stays the authoritative model format (section 3.2).
