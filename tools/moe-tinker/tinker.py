#!/usr/bin/env python3
"""Native desktop control panel for the Vulkan hierarchical-MoE runtime."""

import argparse
import json
import queue
import threading
import urllib.error
import urllib.request
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import DEFAULTS, State  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "moe-tinker.json"


class TinkerApp(tk.Tk):
    def __init__(self, config_path):
        super().__init__()
        self.title("Vulkan MoE Tinker")
        self.geometry("1120x780")
        self.minsize(940, 660)
        self.state_controller = State(config_path)
        self.events = queue.Queue()
        self.vars = {}
        self.device_ids = []
        self.chat_history = []
        self._closing = False

        self._configure_style()
        self._build_ui()
        self._load_variables()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._drain_events)
        self.after(250, self._refresh_status)
        self.after(500, self.discover_devices)

    def _configure_style(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Status.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Danger.TButton", foreground="#9b1c1c")

    def _build_ui(self):
        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        ttk.Label(top, text="Vulkan MoE Tinker", style="Title.TLabel").pack(side="left")
        self.status_label = ttk.Label(top, text="Stopped", style="Status.TLabel")
        self.status_label.pack(side="left", padx=20)
        ttk.Button(top, text="Discover GPUs", command=self.discover_devices).pack(side="right")
        ttk.Button(top, text="Stop", style="Danger.TButton", command=self.stop_server).pack(side="right", padx=6)
        ttk.Button(top, text="Save + Start", command=self.start_server).pack(side="right")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.runtime_tab = ttk.Frame(self.tabs, padding=12)
        self.moe_tab = ttk.Frame(self.tabs, padding=12)
        self.chat_tab = ttk.Frame(self.tabs, padding=12)
        self.logs_tab = ttk.Frame(self.tabs, padding=12)
        self.metrics_tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.runtime_tab, text="Runtime & GPUs")
        self.tabs.add(self.moe_tab, text="MoE Tuning")
        self.tabs.add(self.chat_tab, text="Chat")
        self.tabs.add(self.logs_tab, text="Logs")
        self.tabs.add(self.metrics_tab, text="Metrics")
        self._build_runtime_tab()
        self._build_moe_tab()
        self._build_chat_tab()
        self._build_logs_tab()
        self._build_metrics_tab()

    def _var(self, key, kind="str"):
        if key not in self.vars:
            cls = {"bool": tk.BooleanVar, "int": tk.IntVar, "float": tk.DoubleVar}.get(kind, tk.StringVar)
            self.vars[key] = cls(self)
        return self.vars[key]

    def _entry(self, parent, row, label, key, kind="str", width=42, browse=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
        entry = ttk.Entry(parent, textvariable=self._var(key, kind), width=width)
        entry.grid(row=row, column=1, sticky="ew", pady=5)
        if browse:
            ttk.Button(parent, text="Browse...", command=browse).grid(row=row, column=2, padx=(8, 0), pady=5)
        return entry

    def _combo(self, parent, row, label, key, values, width=28):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
        combo = ttk.Combobox(parent, textvariable=self._var(key), values=values, width=width)
        combo.grid(row=row, column=1, sticky="ew", pady=5)
        return combo

    def _check(self, parent, row, label, key):
        ttk.Checkbutton(parent, text=label, variable=self._var(key, "bool")).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=4)

    def _build_runtime_tab(self):
        left = ttk.LabelFrame(self.runtime_tab, text="Model and server", padding=12)
        right = ttk.LabelFrame(self.runtime_tab, text="Vulkan devices", padding=12)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))
        left.columnconfigure(1, weight=1)
        right.columnconfigure(1, weight=1)

        self._entry(left, 0, "GGUF model", "model", browse=self._choose_model)
        self._entry(left, 1, "llama-server.exe", "llama_server", browse=self._choose_server)
        self._entry(left, 2, "Model alias", "model_alias")
        self._entry(left, 3, "Listen host", "llama_host")
        self._entry(left, 4, "OpenAI port", "llama_port", "int")
        self._entry(left, 5, "API key (optional)", "api_key")
        self._entry(left, 6, "Context size", "ctx_size", "int")
        self._entry(left, 7, "GPU layers", "ngl", "int")
        self._check(left, 8, "Enable metrics endpoint", "metrics")
        self._check(left, 9, "Skip startup warmup", "no_warmup")
        self._entry(left, 10, "MoE trace JSONL (optional)", "trace_path", browse=self._choose_trace)

        ttk.Label(right, text="Detected hardware").grid(row=0, column=0, sticky="nw", pady=5)
        self.device_text = tk.Text(right, height=7, width=48, state="disabled", font=("Consolas", 9))
        self.device_text.grid(row=0, column=1, columnspan=2, sticky="nsew", pady=5)
        self.primary_combo = self._combo(right, 1, "Primary GPU", "primary_device", [])
        self._entry(right, 2, "Secondary GPU(s)", "secondary_devices")
        self._entry(right, 3, "Main GPU index", "main_gpu", "int")
        self._combo(right, 4, "Split mode", "split_mode", ["layer", "row", "none"])
        self._entry(right, 5, "Tensor split", "tensor_split")
        self._entry(right, 6, "Primary reserve (MiB)", "primary_reserve_mb", "int")
        self._entry(right, 7, "Secondary reserve (MiB)", "secondary_reserve_mb", "int")
        ttk.Label(right, text="OpenAI base URL").grid(row=8, column=0, sticky="w", pady=5)
        self.endpoint_label = ttk.Label(right, text="")
        self.endpoint_label.grid(row=8, column=1, sticky="w", pady=5)
        ttk.Button(right, text="Copy URL", command=self._copy_endpoint).grid(row=8, column=2, padx=5)
        ttk.Button(right, text="Auto-tune hardware", command=self.autotune).grid(
            row=9, column=0, columnspan=3, sticky="ew", pady=(14, 4))
        right.rowconfigure(0, weight=1)

    def _build_moe_tab(self):
        left = ttk.LabelFrame(self.moe_tab, text="Hierarchical residency", padding=12)
        right = ttk.LabelFrame(self.moe_tab, text="Prediction and scheduling", padding=12)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))
        left.columnconfigure(1, weight=1)
        right.columnconfigure(1, weight=1)
        self._check(left, 0, "Enable hierarchical MoE runtime", "moe_runtime")
        self._check(left, 1, "Keep expert tensors CPU-backed", "cpu_moe")
        self._entry(left, 2, "Host RAM cache (GiB)", "host_cache_gb", "int")
        self._entry(left, 3, "Storage / GGUF path", "storage_path", browse=self._choose_storage)
        self._combo(left, 4, "Storage backend", "storage_backend", ["mmap"])
        self._entry(left, 5, "GPU slots per layer", "cache_slots_per_layer", "int")
        self._entry(left, 6, "Primary expert weight", "primary_expert_weight", "int")
        self._entry(left, 7, "Secondary expert weight", "secondary_expert_weight", "int")
        ttk.Label(left, text="mmap uses the async predictive page-touch worker for prefetch.",
                  wraplength=400).grid(row=8, column=0, columnspan=3, sticky="w", pady=12)

        self._combo(right, 0, "Scheduler", "scheduler_policy", ["adaptive", "weighted", "balanced"])
        self._combo(right, 1, "Cache policy", "cache_policy", ["predictive_lru", "lru"])
        self._combo(right, 2, "Predictor", "predictor_type", ["transition", "none"])
        self._entry(right, 3, "Lookahead layers", "lookahead_layers", "int")
        self._entry(right, 4, "Predictor top-k (0 = model top-k)", "predictor_top_k", "int")
        self._entry(right, 5, "Prefetch queue depth", "max_queue_depth", "int")
        self._entry(right, 6, "Prediction max age", "max_age_events", "int")
        ttk.Button(right, text="Save settings", command=self.save_settings).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=(18, 5))

    def _build_chat_tab(self):
        options = ttk.Frame(self.chat_tab)
        options.pack(fill="x", pady=(0, 8))
        ttk.Label(options, text="System prompt").pack(side="left")
        self.system_prompt = tk.StringVar(value="You are a helpful assistant.")
        ttk.Entry(options, textvariable=self.system_prompt).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(options, text="Temperature").pack(side="left")
        self.temperature = tk.DoubleVar(value=0.7)
        ttk.Spinbox(options, from_=0.0, to=2.0, increment=0.1, textvariable=self.temperature,
                    width=6).pack(side="left", padx=6)
        ttk.Label(options, text="Max tokens").pack(side="left")
        ttk.Spinbox(options, from_=1, to=32768, increment=128,
                    textvariable=self._var("chat_max_tokens", "int"), width=8).pack(side="left", padx=6)
        ttk.Button(options, text="Clear", command=self._clear_chat).pack(side="right")
        self.chat_output = tk.Text(self.chat_tab, wrap="word", state="disabled", font=("Segoe UI", 10))
        self.chat_output.pack(fill="both", expand=True)
        prompt_row = ttk.Frame(self.chat_tab)
        prompt_row.pack(fill="x", pady=(8, 0))
        self.prompt = tk.Text(prompt_row, height=4, wrap="word")
        self.prompt.pack(side="left", fill="x", expand=True)
        self.prompt.bind("<Control-Return>", lambda _event: self.send_chat())
        self.send_button = ttk.Button(prompt_row, text="Send\nCtrl+Enter", command=self.send_chat)
        self.send_button.pack(side="left", fill="y", padx=(8, 0))

    def _build_logs_tab(self):
        bar = ttk.Frame(self.logs_tab)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Button(bar, text="Refresh", command=self._refresh_logs).pack(side="left")
        ttk.Button(bar, text="Open log folder", command=self._open_log_folder).pack(side="left", padx=6)
        self.logs = tk.Text(self.logs_tab, wrap="none", state="disabled", font=("Consolas", 9))
        self.logs.pack(fill="both", expand=True)

    def _build_metrics_tab(self):
        bar = ttk.Frame(self.metrics_tab)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Button(bar, text="Refresh", command=self.refresh_metrics).pack(side="left")
        ttk.Label(bar, text="Live Prometheus counters from llama-server").pack(side="left", padx=10)
        self.metrics = tk.Text(self.metrics_tab, wrap="none", state="disabled", font=("Consolas", 10))
        self.metrics.pack(fill="both", expand=True)

    def _load_variables(self):
        for key, default in DEFAULTS.items():
            kind = "bool" if isinstance(default, bool) else "int" if isinstance(default, int) else "str"
            self._var(key, kind).set(self.state_controller.config.get(key, default))
        if not self.vars["llama_server"].get():
            candidate = ROOT / "build" / "bin" / "Release" / "llama-server.exe"
            if candidate.exists():
                self.vars["llama_server"].set(str(candidate))
        self._update_endpoint()

    def _collect(self):
        for key, var in self.vars.items():
            try:
                self.state_controller.config[key] = var.get()
            except tk.TclError as exc:
                raise ValueError("Invalid value for %s" % key) from exc

    def save_settings(self):
        try:
            self._collect()
            self.state_controller.save()
            self._update_endpoint()
            self.status_label.configure(text="Settings saved")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save settings", str(exc), parent=self)

    def _background(self, name, action):
        def run():
            try:
                self.events.put((name, action(), None))
            except Exception as exc:  # surfaced in the UI
                self.events.put((name, None, exc))
        threading.Thread(target=run, daemon=True).start()

    def discover_devices(self):
        self.status_label.configure(text="Discovering Vulkan GPUs...")
        try:
            self._collect()
        except ValueError:
            pass
        self._background("devices", self.state_controller.discover_devices)

    def start_server(self):
        try:
            self._collect()
            self.state_controller.save()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self)
            return
        self.status_label.configure(text="Starting model...")
        self._background("start", lambda: (self.state_controller.start(), self.state_controller.status())[1])

    def stop_server(self):
        self.status_label.configure(text="Stopping...")
        self._background("stop", lambda: (self.state_controller.stop(), self.state_controller.status())[1])

    def autotune(self):
        if not messagebox.askyesno("Auto-tune", "Benchmark several placement modes? This can take a few minutes.", parent=self):
            return
        try:
            self._collect()
            self.state_controller.save()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self)
            return
        self.status_label.configure(text="Auto-tuning...")
        self._background("autotune", self.state_controller.autotune)

    def send_chat(self):
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            return
        self.prompt.delete("1.0", "end")
        self.chat_history.append({"role": "user", "content": prompt})
        self._append_chat("You", prompt)
        self.send_button.configure(state="disabled")
        self._collect()
        messages = []
        if self.system_prompt.get().strip():
            messages.append({"role": "system", "content": self.system_prompt.get().strip()})
        messages.extend(self.chat_history)
        payload = {"model": self.vars["model_alias"].get(), "messages": messages,
                   "temperature": self.temperature.get(),
                   "max_tokens": self.vars["chat_max_tokens"].get(), "stream": False}

        def request():
            host = self.vars["llama_host"].get()
            if host in ("0.0.0.0", "::"):
                host = "127.0.0.1"
            url = "http://%s:%s/v1/chat/completions" % (host, self.vars["llama_port"].get())
            headers = {"Content-Type": "application/json"}
            if self.vars["api_key"].get():
                headers["Authorization"] = "Bearer " + self.vars["api_key"].get()
            req = urllib.request.Request(url, json.dumps(payload).encode(), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=600) as response:
                return json.loads(response.read().decode())
        self._background("chat", request)

    def _drain_events(self):
        try:
            while True:
                name, result, error = self.events.get_nowait()
                if error:
                    if name == "chat":
                        self._append_chat("Error", str(error))
                        self.send_button.configure(state="normal")
                    elif name == "metrics":
                        self._set_text(self.metrics, "Metrics unavailable: %s" % error)
                    else:
                        self.status_label.configure(text="%s failed" % name.capitalize())
                        messagebox.showerror("%s failed" % name.capitalize(), str(error), parent=self)
                    continue
                if name == "devices":
                    devices = result.get("devices", [])
                    self.device_ids = [item["id"] for item in devices]
                    self.primary_combo.configure(values=self.device_ids)
                    lines = ["%s  %s  %s MiB (%s free)" %
                             (d["id"], d["name"], d["memory_mib"], d.get("free_mib", "?")) for d in devices]
                    self._set_text(self.device_text, "\n".join(lines) or result.get("raw", "No Vulkan devices found"))
                    self.status_label.configure(text="%d Vulkan GPU(s) found" % len(devices))
                elif name in ("start", "stop"):
                    self.status_label.configure(text="Running (PID %s)" % result["pid"] if result["running"] else "Stopped")
                    self._refresh_logs()
                elif name == "autotune":
                    self._load_variables()
                    selected = result.get("selected")
                    self.status_label.configure(text="Auto-tune complete")
                    messagebox.showinfo("Auto-tune complete",
                                        "Selected: %s" % (selected.get("name") if selected else "no successful mode"), parent=self)
                elif name == "chat":
                    choice = result.get("choices", [{}])[0]
                    content = choice.get("message", {}).get("content", "")
                    self.chat_history.append({"role": "assistant", "content": content})
                    self._append_chat("Model", content)
                    self.send_button.configure(state="normal")
                elif name == "metrics":
                    self._set_text(self.metrics, result)
        except queue.Empty:
            pass
        if not self._closing:
            self.after(100, self._drain_events)

    def _refresh_status(self):
        status = self.state_controller.status()
        if status["running"]:
            self.status_label.configure(text="Running (PID %s)" % status["pid"])
        self._update_endpoint()
        self.refresh_metrics(background=True)
        if not self._closing:
            self.after(1000, self._refresh_status)

    def refresh_metrics(self, background=False):
        def request():
            host = self.vars["llama_host"].get()
            if host in ("0.0.0.0", "::"):
                host = "127.0.0.1"
            url = "http://%s:%s/metrics" % (host, self.vars["llama_port"].get())
            with urllib.request.urlopen(url, timeout=2) as response:
                text = response.read().decode("utf-8", "replace")
            lines = [line for line in text.splitlines()
                     if line.startswith("#") or "moe_" in line]
            return "\n".join(lines) if lines else "No MoE metrics reported yet."
        self._background("metrics", request)

    def _refresh_logs(self):
        self._set_text(self.logs, self.state_controller.logs())
        self.logs.see("end")

    @staticmethod
    def _set_text(widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _append_chat(self, speaker, content):
        self.chat_output.configure(state="normal")
        self.chat_output.insert("end", "%s:\n%s\n\n" % (speaker, content))
        self.chat_output.configure(state="disabled")
        self.chat_output.see("end")

    def _clear_chat(self):
        self.chat_history.clear()
        self._set_text(self.chat_output, "")

    def _update_endpoint(self):
        host = str(self.vars.get("llama_host", tk.StringVar(value="127.0.0.1")).get())
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        port = self.vars.get("llama_port", tk.IntVar(value=8080)).get()
        self.endpoint_label.configure(text="http://%s:%s/v1" % (host, port))

    def _copy_endpoint(self):
        self.clipboard_clear()
        self.clipboard_append(self.endpoint_label.cget("text"))

    def _choose_model(self):
        path = filedialog.askopenfilename(title="Select GGUF model", filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")])
        if path:
            self.vars["model"].set(path)

    def _choose_server(self):
        path = filedialog.askopenfilename(title="Select llama-server", filetypes=[("Executable", "*.exe"), ("All files", "*.*")])
        if path:
            self.vars["llama_server"].set(path)

    def _choose_storage(self):
        path = filedialog.askopenfilename(
            title="Select GGUF or expert storage file",
            filetypes=[("GGUF / storage files", "*.gguf;*.bin;*.mmap"), ("All files", "*.*")])
        if path:
            self.vars["storage_path"].set(path)

    def _choose_trace(self):
        path = filedialog.asksaveasfilename(
            title="Save MoE trace JSONL", defaultextension=".jsonl",
            filetypes=[("JSONL trace", "*.jsonl"), ("All files", "*.*")])
        if path:
            self.vars["trace_path"].set(path)

    def _open_log_folder(self):
        import os
        os.startfile(str(self.state_controller.log_path.parent))

    def _on_close(self):
        self._closing = True
        if self.state_controller.status()["running"]:
            if not messagebox.askyesno("Close Tinker", "Stop the model server before closing?", parent=self):
                self.destroy()
                return
            self.state_controller.stop()
        self.destroy()


def main():
    parser = argparse.ArgumentParser(description="Native Vulkan MoE Tinker GUI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--start", action="store_true", help="start the configured model after opening")
    args = parser.parse_args()
    app = TinkerApp(args.config)
    if args.start:
        app.after(350, app.start_server)
    app.mainloop()


if __name__ == "__main__":
    main()
