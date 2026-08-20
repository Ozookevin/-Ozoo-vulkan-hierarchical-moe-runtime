# Vulkan Hierarchical MoE Runtime

This repository is an experimental Vulkan-first fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for running very large Mixture-of-Experts (MoE) models across multiple GPUs, host RAM, and SSD-backed storage.

The project was built and tested on a Windows system with an AMD Radeon Pro V620 and an AMD Radeon RX 7900 XTX. Its primary acceptance test is an OpenAI GPT-OSS 120B Q4 model whose 62.8 GB GGUF is larger than the available combined VRAM.

## What this fork adds

The runtime treats model memory as a hierarchy:

```text
SSD / memory-mapped GGUF
          ↓ predictive prefetch
Host RAM expert cache
          ↓ bounded upload
Vulkan GPU 0 cache  ⇄  Vulkan GPU 1 cache
          ↓
Expert computation on the GPU that owns the expert
```

- Per-device persistent GPU expert slots with LRU/predictive eviction.
- Ordered multi-GPU placement with configurable reserves and expert work weights.
- Host-RAM staging and mmap/SSD backing for models larger than VRAM.
- Router observation, transition prediction, bounded asynchronous prefetch, and useful/wasted prediction metrics.
- Resident-expert execution: an expert already on a secondary GPU is computed there; it is not copied to the primary GPU merely because that GPU is designated “main.”
- Prometheus telemetry, per-device execution counters, GPU-to-GPU transfer counters, and optional JSONL router traces.
- Native Python/Tkinter “Tinker” control panel for GPU selection, cache tiers, predictor settings, API configuration, logs, metrics, and chat.
- OpenAI-compatible `llama-server` integration for Open WebUI.

The feature is opt-in. Vanilla llama.cpp behavior remains unchanged unless `--moe-runtime` or `--moe-config` is used.

## Verified results

On the GPT-OSS 120B Q4 test model:

| Test | Result |
| --- | ---: |
| Model size | 62.8 GB |
| Vulkan devices | V620 + RX 7900 XTX |
| Stable profile | 24 GPU slots/layer, 8 GiB host cache |
| Cold generation | ~0.7–0.8 tok/s |
| Warm generation | ~5.9 tok/s; best observed ~6.5 tok/s |
| GPU→GPU expert transfers | 0 bytes |
| Warm SSD reads | 0 bytes |
| Device execution | balanced across both GPUs |

The cold request pays the cost of bringing relevant experts into the hierarchy. Subsequent requests reuse the persistent GPU cache. In one warm measurement, the third request reached 6.55 tok/s with zero additional SSD reads and 1,454 GPU-resident expert hits.

These numbers are hardware- and model-specific; they are measurements, not performance guarantees.

## Quick start on the tested system

Build with Visual Studio 2022 and CMake. The Vulkan backend must be enabled in the normal llama.cpp configuration. The resulting binaries are placed under `build/bin/Release/`.

Example server launch for the tested 120B model:

```powershell
E:\moe-runtime\llama.cpp\build\bin\Release\llama-server.exe `
  -m F:\models\gpt-oss-120b-Q4_K_M.gguf `
  --device Vulkan1,Vulkan0 `
  --split-mode layer `
  --tensor-split 1,1 `
  --main-gpu 0 `
  -ngl 99 `
  --cpu-moe `
  --moe-config E:\moe-runtime\llama.cpp\build\moe-cache-host1.runtime.yaml `
  --host 127.0.0.1 `
  --port 18081 `
  --metrics
```

The profile used for the warm benchmark is:

```yaml
runtime:
  backend: vulkan
moe:
  enabled: true
  predictor:
    type: transition
    top_k: 0              # use the model's routed top-k
    lookahead_layers: 2
    max_queue_depth: 64
    max_age_events: 8
  cache:
    policy: predictive_lru
    slots_per_layer: 24
  host_cache:
    max_gb: 8
  storage:
    backend: mmap
  telemetry:
    enabled: true
```

## Open WebUI and API

Use this OpenAI-compatible base URL in Open WebUI:

```text
http://127.0.0.1:18081/v1
```

The server supports `/v1/models`, non-streaming and streaming `/v1/chat/completions`, optional API keys, CORS, and `/metrics`.

## Tinker GUI

Launch the native desktop control panel:

```powershell
python tools/moe-tinker/tinker.py
```

It provides:

- Primary GPU and ordered secondary GPU selection.
- Split mode, tensor split, GPU layers, and context size.
- GPU cache slots, VRAM reserves, host cache size, and storage path.
- Predictor type, top-k, lookahead, queue depth, and expiry age.
- OpenAI host/port/API-key settings.
- Local chat, live logs, Prometheus metrics, and optional JSONL trace-file selection.

## Trace export

Add a trace path to the runtime YAML:

```yaml
moe:
  telemetry:
    trace_path: E:\\traces\\gpt-oss-120b.jsonl
```

The recorder writes append-only JSONL router events containing token index, layer, selected expert IDs, and router scores. It is observational and cannot change model output.

## Building and testing

The standalone runtime has no Vulkan dependency and can be built independently:

```powershell
cmake -S moe-runtime -B moe-runtime/build
cmake --build moe-runtime/build --config Release
ctest --test-dir moe-runtime/build -C Release --output-on-failure
```

The configured suite contains nine tests covering expert discovery, cache policies, host/storage tiers, predictor behavior, configuration, router observation, and runtime placement. The native Tinker tests can be run with:

```powershell
python -m unittest discover -s tools/moe-tinker -p "test_*.py"
```

## Architecture and source map

| Area | Location |
| --- | --- |
| Runtime configuration and policies | `moe-runtime/include/moe/`, `moe-runtime/src/` |
| Expert registry/discovery | `src/llama-moe.*`, `moe-runtime/*expert*` |
| GPU cache and graph integration | `src/llama-context.cpp`, `src/llama-graph.cpp` |
| Router observation/prediction | `moe-runtime/*router*`, `moe-runtime/*predictor*` |
| Storage and host tier | `moe-runtime/*mmap*`, `moe-runtime/*host_cache*` |
| Server metrics/API | `tools/server/server-task.cpp`, `tools/server/server-context.cpp` |
| Native control panel | `tools/moe-tinker/` |
| Design specification | `moe-runtime/README.md` and the project blueprint |

## Findings and limitations

- A larger cache is not automatically faster: 32 slots/layer was less reliable at server startup on the test machine, while 24 slots/layer was stable and fast.
- More aggressive prediction (`lookahead_layers: 4`, `top_k: 4`) increased cold latency without improving warm throughput for GPT-OSS 120B. The conservative predictor profile is currently preferred.
- Host RAM is a staging tier, not a replacement for VRAM. Some CPU address space remains because the GGUF is memory-mapped and larger than available VRAM.
- The current optimization target is warm decode throughput and avoiding repeated SSD reads. Cold-start performance remains inherently slower.
- Architecture adapters and graph variants that do not expose cacheable routed expert tensors retain llama.cpp’s stock execution path.

## Upstream llama.cpp

The remainder of this document contains the upstream llama.cpp project documentation and conventions. The upstream project provides the GGUF loader, tokenizer, model implementations, Vulkan backend, CLI, server, quantization formats, and general hardware support on which this runtime is built.

# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly)](https://github.com/ggml-org/llama.cpp/releases)
[![Server](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[manifesto](https://github.com/ggml-org/llama.cpp/discussions/205) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Abartowski1182%20OR%20author%3Ahipudding%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3A0cc4m%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [compile times](https://github.com/ggml-org/llama.cpp-dev/blob/master/README-compile-times.md) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon [In Progress]](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
