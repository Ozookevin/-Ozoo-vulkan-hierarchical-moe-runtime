import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import State


class TinkerStateTests(unittest.TestCase):
    def make_state(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "profile.json"
        path.write_text(json.dumps({
            "model": "E:\\models\\large.gguf",
            "model_alias": "large-moe",
            "llama_server": "E:\\bin\\llama-server.exe",
            "primary_device": "Vulkan1",
            "secondary_devices": "Vulkan0,Vulkan2",
            "llama_port": 18082,
            "api_key": "test-key",
            "cpu_moe": True,
            "cache_slots_per_layer": 8,
            "primary_expert_weight": 3,
            "secondary_expert_weight": 1,
        }), encoding="utf-8")
        return State(path)

    def test_generated_paths_are_absolute(self):
        state = self.make_state()
        self.assertTrue(state.path.is_absolute())
        self.assertTrue(state.runtime_config_path.is_absolute())

    def test_command_contains_openai_and_gpu_settings(self):
        state = self.make_state()
        command = state.command()
        self.assertEqual(command[command.index("--device") + 1], "Vulkan1,Vulkan0,Vulkan2")
        self.assertEqual(command[command.index("--port") + 1], "18082")
        self.assertEqual(command[command.index("--api-key") + 1], "test-key")
        self.assertIn("--cpu-moe", command)
        self.assertIn(str(state.runtime_config_path), command)

    def test_runtime_profile_persists_cache_and_device_weights(self):
        state = self.make_state()
        state.save()
        runtime = state.runtime_config_path.read_text(encoding="utf-8")
        self.assertIn("slots_per_layer: 8", runtime)
        self.assertIn("expert_weight: 3", runtime)
        self.assertEqual(runtime.count("role: secondary"), 2)


if __name__ == "__main__":
    unittest.main()
