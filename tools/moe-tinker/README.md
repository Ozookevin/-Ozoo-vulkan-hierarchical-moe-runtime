# MoE Tinker

Launch the native Python desktop application:

```powershell
python tools/moe-tinker/tinker.py
```

Pass `--start` to launch the saved model automatically when the GUI opens.

The Tkinter GUI persists `moe-tinker.json`, discovers Vulkan devices, launches
the Vulkan `llama-server`, displays live logs, runs the hardware auto-tuner,
and includes a chat client for immediate testing. It controls the primary GPU
and ordered secondary GPUs, main GPU index, split mode, tensor split, GPU
layers, context size, MoE mode, OpenAI host/port/key, cache tiers, per-device
VRAM reserve and expert weights, scheduler policy, and predictive prefetch.

The OpenAI-compatible endpoint is the configured server URL plus `/v1`; paste
that URL and the optional API key into Open WebUI. Metrics remain available at
the llama-server `/metrics` endpoint.

`server.py` is retained as an optional headless control API for automation, but
the supported interactive Tinker is the native `tinker.py` desktop app.
