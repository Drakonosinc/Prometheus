import json, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPrometheusCliAndScripts(unittest.TestCase):
    def test_probe_json_includes_gpu_and_wsl_keys(self):
        res = subprocess.run([sys.executable, str(ROOT / "prometheus.py"), "probe", "--json"],
                             capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
        self.assertIn("gpus", data)
        self.assertIsInstance(data["gpus"], list)
        self.assertIn("wsl", data)
        self.assertIn("available", data["wsl"])
        self.assertIn("distros", data["wsl"])

    def test_desktop_dry_run_command(self):
        res = subprocess.run([sys.executable, str(ROOT / "prometheus.py"), "desktop", "--dry-run"],
                             capture_output=True, text=True, check=True)
        self.assertIn("desktop", res.stdout.lower())
        self.assertIn("npm", res.stdout.lower())
        if sys.platform.startswith("win"):
            self.assertIn("npm.cmd", res.stdout.lower())

    def test_vm_scripts_parameterized_and_lf_only(self):
        run_vm = (ROOT / "infra/vm/run_vm.sh").read_bytes()
        setup_hp = (ROOT / "infra/wsl/setup_hugepages.sh").read_bytes()
        self.assertNotIn(b"\r\n", run_vm)
        self.assertNotIn(b"\r\n", setup_hp)
        txt_vm = run_vm.decode("utf-8")
        self.assertIn('RAM_MB="${RAM_MB:-8192}"', txt_vm)
        self.assertIn('THROTTLE_ENABLED="${THROTTLE_ENABLED:-1}"', txt_vm)
        self.assertIn('API_PORT="${API_PORT:-8080}"', txt_vm)
        self.assertIn('hostfwd=tcp:127.0.0.1:${API_PORT}-:8080', txt_vm)
        txt_hp = setup_hp.decode("utf-8")
        self.assertIn('RAM_MB="${RAM_MB:-8192}"', txt_hp)
        self.assertIn('TARGET_HUGEPAGES="${TARGET_HUGEPAGES:-$(( (RAM_MB + 1023) / 1024 ))}"', txt_hp)
