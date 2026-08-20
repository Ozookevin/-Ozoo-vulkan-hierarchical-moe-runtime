#!/usr/bin/env python3
"""Small local control plane for the Vulkan hierarchical-MoE server.

It deliberately uses only the Python standard library so it works on the
Windows development machine without another package manager.  The llama.cpp
server remains the OpenAI-compatible inference endpoint; this process owns
the editable launch configuration and proxies the dashboard requests.
"""
import argparse
import datetime
import json
import re
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UI = ROOT / "index.html"
DEFAULTS = {
    "model": "",
    "model_alias": "moe-model",
    "llama_server": "",
    "llama_host": "127.0.0.1",
    "llama_port": 8080,
    "api_key": "",
    "primary_device": "Vulkan0",
    "secondary_devices": "Vulkan1",
    "devices": "Vulkan0,Vulkan1",  # legacy persisted-config compatibility
    "main_gpu": 0,
    "split_mode": "layer",
    "tensor_split": "",
    "ngl": 99,
    "ctx_size": 8192,
    "moe_runtime": True,
    "cpu_moe": False,
    "host_cache_gb": 32,
    "storage_path": "",
    "storage_backend": "mmap",
    "scheduler_policy": "adaptive",
    "cache_policy": "predictive_lru",
    "cache_slots_per_layer": 32,
    "predictor_type": "transition",
    "predictor_top_k": 0,
    "lookahead_layers": 2,
    "max_queue_depth": 64,
    "max_age_events": 8,
    "primary_reserve_mb": 2048,
    "secondary_reserve_mb": 1024,
    "primary_expert_weight": 3,
    "secondary_expert_weight": 1,
    "metrics": True,
    "trace_path": "",
    "no_warmup": True,
    "auto_restart": True,
    "chat_max_tokens": 512,
}


class State:
    def __init__(self, path):
        # Keep every generated path absolute because llama-server runs with the
        # Tinker directory as its working directory. Relative --config paths
        # would otherwise produce a duplicated tools/moe-tinker prefix.
        self.path = Path(path).expanduser().resolve()
        self.runtime_config_path = self.path.with_suffix(".runtime.yaml")
        self.log_path = self.path.with_suffix(".llama-server.log")
        self.hardware_profile_path = self.path.with_suffix(".hardware-profile.json")
        self.lock = threading.RLock()
        self.process = None
        self.log_file = None
        self.last_exit_code = None
        self.config = dict(DEFAULTS)
        self.load()

    def load(self):
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.config.update(saved)
                if "primary_device" not in saved and saved.get("devices"):
                    ordered = [item.strip() for item in saved["devices"].split(",") if item.strip()]
                    if ordered:
                        self.config["primary_device"] = ordered[0]
                        self.config["secondary_devices"] = ",".join(ordered[1:])
            except (OSError, ValueError):
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")
        self.save_runtime_config()

    def save_runtime_config(self):
        c = self.config
        lines = [
            "runtime:",
            "  backend: vulkan",
            "moe:",
            "  enabled: true",
            "  scheduler:",
            "    policy: %s" % c["scheduler_policy"],
            "  predictor:",
            "    type: %s" % c["predictor_type"],
            "    top_k: %s" % c["predictor_top_k"],
            "    lookahead_layers: %s" % c["lookahead_layers"],
            "    max_queue_depth: %s" % c["max_queue_depth"],
            "    max_age_events: %s" % c["max_age_events"],
            "  cache:",
            "    policy: %s" % c["cache_policy"],
            "    slots_per_layer: %s" % c["cache_slots_per_layer"],
            "  devices:",
            "    auto_discover: true",
            "    overrides:",
            "      - id: 0",
            "        role: primary",
            "        reserve_vram_mb: %s" % c["primary_reserve_mb"],
            "        expert_weight: %s" % c["primary_expert_weight"],
        ]
        secondary = [item.strip() for item in c.get("secondary_devices", "").split(",") if item.strip()]
        for index, _ in enumerate(secondary, start=1):
            lines += [
                "      - id: %d" % index,
                "        role: secondary",
                "        reserve_vram_mb: %s" % c["secondary_reserve_mb"],
                "        expert_weight: %s" % c["secondary_expert_weight"],
            ]
        lines += [
            "  host_cache:",
            "    max_gb: %s" % c["host_cache_gb"],
            "  storage:",
            "    backend: %s" % c["storage_backend"],
            "    path: %s" % c["storage_path"],
            "  telemetry:",
            "    enabled: %s" % str(bool(c["metrics"])).lower(),
            "    trace_path: %s" % c.get("trace_path", ""),
        ]
        self.runtime_config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def command(self):
        c = self.config
        exe = c.get("llama_server") or "llama-server.exe"
        ordered_devices = [c.get("primary_device", "").strip()]
        ordered_devices += [item.strip() for item in c.get("secondary_devices", "").split(",")]
        devices = ",".join(item for item in ordered_devices if item) or c.get("devices", "")
        cmd = [exe, "-m", c["model"], "--alias", c["model_alias"],
               "--host", c["llama_host"], "--port", str(c["llama_port"]),
               "-ngl", str(c["ngl"]), "-c", str(c["ctx_size"]), "--device", devices,
               "--main-gpu", str(c["main_gpu"]), "--split-mode", c["split_mode"]]
        if c.get("tensor_split"):
            cmd += ["--tensor-split", c["tensor_split"]]
        if c.get("moe_runtime", True):
            cmd += ["--moe-config", str(self.runtime_config_path)]
        if c.get("cpu_moe"):
            cmd += ["--cpu-moe"]
        if c.get("api_key"):
            cmd += ["--api-key", c["api_key"]]
        if c.get("metrics", True):
            cmd += ["--metrics"]
        if c.get("no_warmup", True):
            cmd += ["--no-warmup"]
        return cmd

    def start(self):
        with self.lock:
            self.stop()
            if not self.config.get("model"):
                raise ValueError("model path is required")
            self.save_runtime_config()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = self.log_path.open("ab", buffering=0)
            self.log_file.write(("\n=== start: %s ===\n" % " ".join(self.command())).encode("utf-8", "replace"))
            self.process = subprocess.Popen(self.command(), cwd=str(ROOT),
                                            stdout=self.log_file, stderr=subprocess.STDOUT)
            self.last_exit_code = None

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.process:
            self.last_exit_code = self.process.poll()
        if self.log_file:
            self.log_file.close()
            self.log_file = None

    def status(self):
        running = bool(self.process and self.process.poll() is None)
        if self.process and not running:
            self.last_exit_code = self.process.returncode
            if self.log_file:
                self.log_file.close()
                self.log_file = None
        return {"running": running,
                "pid": self.process.pid if self.process else None,
                "exit_code": self.last_exit_code,
                "log_path": str(self.log_path),
                "command": self.command() if self.config.get("model") else []}

    def logs(self, max_bytes=65536):
        if not self.log_path.exists():
            return ""
        with self.log_path.open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - max_bytes))
            return source.read().decode("utf-8", "replace")

    def discover_devices(self):
        exe = self.config.get("llama_server") or "llama-server.exe"
        result = subprocess.run([exe, "--list-devices"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=15)
        output = result.stdout + result.stderr
        devices = []
        for line in output.splitlines():
            match = re.match(r"\s*(Vulkan\d+):\s*(.*?)\s*\((\d+) MiB(?:,\s*(\d+) MiB free)?\)", line)
            if match:
                devices.append({"id": match.group(1), "name": match.group(2),
                                "memory_mib": int(match.group(3)),
                                "free_mib": int(match.group(4)) if match.group(4) else None})
        return {"devices": devices, "raw": output, "exit_code": result.returncode}

    def autotune(self):
        with self.lock:
            self.stop()
            if not self.config.get("model"):
                raise ValueError("model path is required")
            server = Path(self.config.get("llama_server") or "llama-server.exe")
            cli_name = "llama-cli.exe" if server.suffix.lower() == ".exe" else "llama-cli"
            cli = server.with_name(cli_name)
            if not cli.exists():
                raise ValueError("llama-cli was not found next to llama-server: %s" % cli)

            original = dict(self.config)
            has_secondary = bool(self.config.get("secondary_devices", "").strip())
            slots = max(4, int(self.config.get("cache_slots_per_layer", 8)))
            candidates = [
                ("full-vram", False, 0, 1, 0),
                ("cpu-moe", True, 0, 1, 0),
                ("primary-cache", True, slots, 1, 0),
            ]
            if has_secondary:
                candidates += [
                    ("weighted-multi-gpu", True, slots, 3, 1),
                    ("balanced-multi-gpu", True, slots, 1, 1),
                ]

            results = []
            devices = ",".join(item for item in [self.config.get("primary_device", "").strip()] +
                               [item.strip() for item in self.config.get("secondary_devices", "").split(",")]
                               if item)
            for name, cpu_moe, cache_slots, primary_weight, secondary_weight in candidates:
                self.config.update({"cpu_moe": cpu_moe, "cache_slots_per_layer": cache_slots,
                                    "primary_expert_weight": primary_weight,
                                    "secondary_expert_weight": secondary_weight,
                                    "predictor_type": "none"})
                self.save_runtime_config()
                cmd = [str(cli), "-m", self.config["model"], "--device", devices,
                       "-ngl", str(self.config["ngl"]), "-c", "512",
                       "--main-gpu", str(self.config["main_gpu"]),
                       "--split-mode", self.config["split_mode"]]
                if self.config.get("tensor_split"):
                    cmd += ["--tensor-split", self.config["tensor_split"]]
                cmd += ["--moe-config", str(self.runtime_config_path), "-p", "Vulkan", "-n", "12",
                        "--temp", "0", "--seed", "42", "--no-warmup", "--single-turn",
                        "--simple-io", "--no-display-prompt", "-lv", "0"]
                if cpu_moe:
                    cmd += ["--cpu-moe"]
                try:
                    run = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
                    text = run.stdout + run.stderr
                    prompt = re.search(r"Prompt:\s*([0-9.]+) t/s", text)
                    generation = re.search(r"Generation:\s*([0-9.]+) t/s", text)
                    results.append({"name": name, "exit_code": run.returncode,
                                    "prompt_tps": float(prompt.group(1)) if prompt else None,
                                    "generation_tps": float(generation.group(1)) if generation else None,
                                    "cpu_moe": cpu_moe, "cache_slots_per_layer": cache_slots,
                                    "primary_expert_weight": primary_weight,
                                    "secondary_expert_weight": secondary_weight})
                except (OSError, subprocess.SubprocessError) as exc:
                    results.append({"name": name, "error": str(exc), "generation_tps": None})

            valid = [item for item in results if item.get("exit_code") == 0 and
                     item.get("generation_tps") is not None]
            self.config = original
            if valid:
                best = max(valid, key=lambda item: item["generation_tps"])
                for key in ("cpu_moe", "cache_slots_per_layer", "primary_expert_weight",
                            "secondary_expert_weight"):
                    self.config[key] = best[key]
                self.config["predictor_type"] = original.get("predictor_type", "transition")
            else:
                best = None
            self.save()
            profile = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "model": self.config["model"], "devices": self.discover_devices()["devices"],
                       "selected": best, "results": results}
            self.hardware_profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
            return {"selected": best, "results": results, "config": self.config,
                    "hardware_profile": str(self.hardware_profile_path)}


def proxy(config, path):
    url = "http://%s:%s%s" % (config["llama_host"], config["llama_port"], path)
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "application/json")
    except (OSError, urllib.error.URLError) as exc:
        return 503, json.dumps({"error": str(exc)}).encode(), "application/json"


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, data, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, PUT, POST, OPTIONS")
            self.end_headers()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_bytes(200, UI.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/config":
                with state.lock:
                    self.send_bytes(200, json.dumps({"config": state.config, "status": state.status()}).encode())
            elif self.path == "/api/status":
                self.send_bytes(200, json.dumps(state.status()).encode())
            elif self.path == "/api/logs":
                self.send_bytes(200, state.logs().encode("utf-8"), "text/plain; charset=utf-8")
            elif self.path == "/api/devices":
                try:
                    self.send_bytes(200, json.dumps(state.discover_devices()).encode())
                except (OSError, subprocess.SubprocessError) as exc:
                    self.send_bytes(503, json.dumps({"error": str(exc)}).encode())
            elif self.path == "/api/models":
                status, data, typ = proxy(state.config, "/v1/models")
                self.send_bytes(status, data, typ)
            elif self.path in ("/api/health", "/api/metrics", "/api/props"):
                status, data, typ = proxy(state.config, self.path[4:])
                self.send_bytes(status, data, typ)
            else:
                self.send_bytes(404, b'{"error":"not found"}')

        def do_PUT(self):
            if self.path != "/api/config":
                self.send_bytes(404, b'{"error":"not found"}')
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                with state.lock:
                    for key in DEFAULTS:
                        if key in body:
                            state.config[key] = body[key]
                    state.save()
                    if state.config.get("auto_restart") and state.status()["running"]:
                        state.start()
                    result = {"config": state.config, "status": state.status()}
                self.send_bytes(200, json.dumps(result).encode())
            except (ValueError, OSError) as exc:
                self.send_bytes(400, json.dumps({"error": str(exc)}).encode())

        def do_POST(self):
            if self.path == "/api/start":
                try:
                    state.start()
                    self.send_bytes(200, json.dumps(state.status()).encode())
                except (ValueError, OSError) as exc:
                    self.send_bytes(400, json.dumps({"error": str(exc)}).encode())
            elif self.path == "/api/stop":
                state.stop()
                self.send_bytes(200, json.dumps(state.status()).encode())
            elif self.path == "/api/autotune":
                try:
                    self.send_bytes(200, json.dumps(state.autotune()).encode())
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    self.send_bytes(400, json.dumps({"error": str(exc)}).encode())
            else:
                self.send_bytes(404, b'{"error":"not found"}')

        def log_message(self, *_):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--config", default=str(ROOT / "moe-tinker.json"))
    args = parser.parse_args()
    state = State(args.config)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print("MoE Tinker: http://%s:%d" % (args.host, args.port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
