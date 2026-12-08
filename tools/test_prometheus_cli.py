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
        self.assertIn('hostfwd=tcp:127.0.0.1:${SSH_PORT}-:22', txt_vm)
        self.assertNotIn('hostfwd=tcp::${SSH_PORT}-:22', txt_vm)
        self.assertIn('SECONDARY_DISK="${SECONDARY_DISK:-}"', txt_vm)
        self.assertNotIn('/mnt/f/prometheus_storage', txt_vm)
        txt_hp = setup_hp.decode("utf-8")
        self.assertIn('RAM_MB="${RAM_MB:-8192}"', txt_hp)
        self.assertIn('TARGET_HUGEPAGES="${TARGET_HUGEPAGES:-$(( (RAM_MB + 1023) / 1024 ))}"', txt_hp)

        prov_bytes = (ROOT / "infra/vm/provision.sh").read_bytes()
        self.assertNotIn(b"\r\n", prov_bytes)
        txt_prov = prov_bytes.decode("utf-8")
        self.assertIn("FORCE_REINSTALL", txt_prov)
        self.assertIn("curl -fL", txt_prov)
        self.assertIn("SHA512SUMS", txt_prov)
        self.assertIn("sha512sum -c", txt_prov)

        ud_bytes = (ROOT / "infra/cloud-init/user-data.template").read_bytes()
        self.assertNotIn(b"\r\n", ud_bytes)
        txt_ud = ud_bytes.decode("utf-8")
        self.assertIn("ssh_pwauth: false", txt_ud)
        self.assertIn("lock_passwd: true", txt_ud)
        self.assertNotIn("plain_text_passwd", txt_ud)

    def test_probe_missing_model_exits_nonzero(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "prometheus.py"), "probe", "--model", "/nonexistent/missing.gguf"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("not found", res.stderr.lower())

    def test_probe_pq2_budget_constants(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "prometheus.py"), "probe", "--model-gib", "6.87", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(res.stdout)
        self.assertEqual(data["model_gib"], 6.87)
        if data.get("ram_gib") is not None and data["ram_gib"] >= 7.72:
            self.assertEqual(data["regime"], "rama_a_in_ram_ternary")

    def test_launch_uses_spec_draft_n_max(self):
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "prometheus.py"),
                "launch",
                "--binary",
                "llama-server",
                "--model",
                "a.gguf",
                "--draft-model",
                "d.gguf",
                "--draft-max",
                "4",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--spec-draft-n-max 4", res.stdout)
        self.assertNotIn("--draft-max", res.stdout)

    def test_quality_eval_requires_allow_exec_for_live_code(self):
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "a4b_quality_eval.py"),
                "--server-url",
                "http://127.0.0.1:8080",
                "--categories",
                "code_python",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--allow-exec", res.stderr)
