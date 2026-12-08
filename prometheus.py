#!/usr/bin/env python3
"""
Prometheus — Real Hardware-Adaptive Runtime & Launcher CLI (Zero-Mock)

Subcommands:
  probe   Detect real host CPU (cores, ISA flags: AVX2/FMA/F16C/AVX512/VNNI), RAM,
          and recommend the appropriate Prometheus execution regime (Rama A Ternary
          in-RAM vs Rama B Out-of-Core io_uring selective residency).
  launch  Generate (or run with --exec) an exact, reproducible llama.cpp / PrismML
          invocation with verified A4b environment flags (no synthetic latencies).
  eval    Run the model-agnostic 36-item quality harness (tools/a4b_quality_eval.py).
  desktop Launch the Prometheus OS Desktop Electron UI (or print command with --dry-run).
  legacy  Delegate to the historical Phase 7-9 orchestrator/simulator if explicitly requested.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
OS_KV_HEADROOM_GIB = 0.85


def _detect_ram_gib() -> Optional[float]:
    sys_name = platform.system()
    if sys_name == "Linux" and os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 * 1024.0), 2)
        except Exception:
            return None
    if sys_name == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / (1024.0 ** 3), 2)
        except Exception:
            return None
    return None


def _detect_cpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count() or 1,
        "physical_cores": None,
        "isa_flags": {},
    }
    if platform.system() == "Linux" and os.path.isfile("/proc/cpuinfo"):
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            flags = set()
            core_ids = set()
            phys_id = "0"
            for line in txt.splitlines():
                if line.startswith("model name") and info["processor"] in ("", "unknown", "x86_64"):
                    info["processor"] = line.split(":", 1)[1].strip()
                elif line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_ids.add((phys_id, line.split(":", 1)[1].strip()))
                elif line.startswith("flags"):
                    flags.update(line.split(":", 1)[1].strip().split())
            if core_ids:
                info["physical_cores"] = len(core_ids)
            for fl in ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni"):
                info["isa_flags"][fl] = fl in flags
        except Exception:
            pass
    elif platform.system() == "Windows":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress)",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                d = json.loads(res.stdout.strip())
                info["processor"] = d.get("Name", info["processor"])
                info["physical_cores"] = d.get("NumberOfCores")
                info["logical_cpus"] = d.get("NumberOfLogicalProcessors", info["logical_cpus"])
        except Exception:
            pass
    return info


def _detect_gpus() -> List[Dict[str, Any]]:
    """Detect physical/virtual GPUs via nvidia-smi or Windows WMI (never raises)."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpus: List[Dict[str, Any]] = []
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if not parts or not parts[0]:
                    continue
                vram_mib: Optional[int] = None
                if len(parts) >= 2:
                    try:
                        vram_mib = int(float(parts[1]))
                    except ValueError:
                        vram_mib = None
                gpus.append({"name": parts[0], "vram_mib": vram_mib})
            if gpus:
                return gpus
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                parsed = json.loads(res.stdout.strip())
                items = [parsed] if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
                gpus = []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("Name")
                    if not name:
                        continue
                    adapter_ram = item.get("AdapterRAM")
                    vram_mib = int(adapter_ram // (1024 * 1024)) if isinstance(adapter_ram, (int, float)) and adapter_ram > 0 else None
                    gpus.append({"name": str(name), "vram_mib": vram_mib})
                return gpus
        except Exception:
            pass
    return []


def _detect_wsl() -> Dict[str, Any]:
    """Check WSL distro registration via registry only (never starts any WSL2 VM)."""
    if platform.system() != "Windows":
        return {"available": False, "distros": []}
    try:
        res = subprocess.run(
            ["wsl", "--list", "--quiet"],
            capture_output=True,
            timeout=3,
        )
        if res.returncode != 0:
            return {"available": False, "distros": []}
        raw = res.stdout or b""
        if b"\x00" in raw or raw.startswith(b"\xff\xfe"):
            txt = raw.decode("utf-16-le", errors="ignore").lstrip("\ufeff")
        else:
            txt = raw.decode("utf-8", errors="ignore")
        distros = [line.replace("\x00", "").strip() for line in txt.splitlines()]
        distros = [d for d in distros if d]
        return {"available": len(distros) > 0, "distros": distros}
    except Exception:
        return {"available": False, "distros": []}


def cmd_probe(args: argparse.Namespace) -> int:
    cpu = _detect_cpu_info()
    ram_gib = _detect_ram_gib()
    gpus = _detect_gpus()
    wsl = _detect_wsl()
    phys = cpu.get("physical_cores") or max(1, cpu["logical_cpus"] // 2)
    rec_threads = phys

    # Estimate model residency fit (Bonsai-27B PTQ1_0 = 5.67 GiB, PQ2_0 = 6.87 GiB, Q4_K_M = 15.33 GiB)
    model_gib = args.model_gib
    if args.model:
        if not os.path.isfile(args.model):
            print(f"ERROR: Model file not found: {args.model}", file=sys.stderr)
            return 2
        model_gib = round(os.path.getsize(args.model) / (1024.0 ** 3), 2)

    avail_for_weights = round(ram_gib - OS_KV_HEADROOM_GIB, 2) if ram_gib is not None else 7.15
    if model_gib <= avail_for_weights:
        regime = "rama_a_in_ram_ternary"
        rationale = (
            f"Model ({model_gib:.2f} GiB) fits inside available RAM budget (~{avail_for_weights:.2f} GiB). "
            "Use Rama A: PTQ1_0 + tinyBLAS_PTQ1K_AVX (A4B_PTQ1_FUSE_TAIL=1) + LLAMA_GDN_REPLAY_CPU=1 "
            "+ speculative draft (zero disk streaming)."
        )
        recommended_env = {
            "LLAMA_GDN_REPLAY_CPU": "1",
            "A4B_PTQ1_FUSE_TAIL": "1",
        }
    else:
        regime = "rama_b_out_of_core_iouring"
        rationale = (
            f"Model ({model_gib:.2f} GiB) exceeds RAM budget (~{avail_for_weights:.2f} GiB). "
            "Use Rama B: io_uring O_DIRECT selective residency (DIP_KEEP=1.0 safe default)."
        )
        recommended_env = {
            "LLAMA_IO_URING": "1",
            "DIP_KEEP": "1.0",
        }

    report = {
        "cpu": cpu,
        "ram_gib": ram_gib,
        "gpus": gpus,
        "wsl": wsl,
        "model_gib": model_gib,
        "recommended_threads": rec_threads,
        "regime": regime,
        "rationale": rationale,
        "recommended_env": recommended_env,
    }
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("=== Prometheus Hardware Probe (Real System Inspection) ===")
        print(f"OS / Arch        : {cpu['os']} / {cpu['arch']}")
        print(f"Processor        : {cpu['processor']}")
        print(f"Cores / Logical  : {cpu['physical_cores']} / {cpu['logical_cpus']}  -> recommended -t {rec_threads}")
        if cpu["isa_flags"]:
            active = [k for k, v in cpu["isa_flags"].items() if v]
            print(f"ISA Flags        : {', '.join(active) if active else 'none detected'}")
        print(f"Total RAM        : {ram_gib} GiB" if ram_gib is not None else "Total RAM        : unknown")
        gpu_str = ", ".join(
            f"{g['name']} ({g['vram_mib']} MiB)" if g.get("vram_mib") is not None else g["name"]
            for g in gpus
        ) if gpus else "none detected"
        print(f"GPUs             : {gpu_str}")
        wsl_str = f"available ({', '.join(wsl['distros'])})" if wsl["available"] else "unavailable"
        print(f"WSL2             : {wsl_str}")
        print(f"Target Model     : {model_gib:.2f} GiB")
        print(f"Selected Regime  : {regime}")
        print(f"Rationale        : {rationale}")
        print(f"Recommended Env  : {recommended_env}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    env_vars: Dict[str, str] = {}
    if args.regime == "rama_a":
        env_vars["LLAMA_GDN_REPLAY_CPU"] = "1" if args.gdn_replay else "0"
        env_vars["A4B_PTQ1_FUSE_TAIL"] = "1" if args.fuse_tail else "0"
        if args.profile_ops:
            env_vars["A4B_PROFILE_OPS"] = "1"
    else:
        env_vars["LLAMA_IO_URING"] = "1"
        env_vars["DIP_KEEP"] = str(args.dip_keep)

    cmd: List[str] = [
        args.binary,
        "-m", args.model,
        "-t", str(args.threads),
        "-c", str(args.ctx_size),
    ]
    if args.draft_model:
        cmd.extend(["-md", args.draft_model, "--spec-draft-n-max", str(args.draft_max)])
    if args.prompt:
        cmd.extend(["-p", args.prompt, "-n", str(args.n_predict)])
    if args.temp is not None:
        cmd.extend(["--temp", str(args.temp)])
    if args.extra:
        cmd.extend(args.extra)

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
    cmd_str = " ".join(shlex.quote(x) for x in cmd)
    print(f"{env_prefix} {cmd_str}")

    if args.exec:
        run_env = os.environ.copy()
        run_env.update(env_vars)
        return subprocess.call(cmd, env=run_env)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    eval_script = BASE_DIR / "tools" / "a4b_quality_eval.py"
    return subprocess.call([sys.executable, str(eval_script)] + args.eval_args)


def resolve_npm_bin() -> str:
    if os.name == "nt":
        return shutil.which("npm.cmd") or shutil.which("npm.exe") or shutil.which("npm") or "npm.cmd"
    return shutil.which("npm") or "npm"


def cmd_desktop(args: argparse.Namespace) -> int:
    desktop_dir = str(BASE_DIR / "desktop")
    npm_bin = resolve_npm_bin()
    if args.dry_run:
        print(" ".join(shlex.quote(x) for x in [npm_bin, "--prefix", desktop_dir, "start"]))
        return 0
    try:
        return subprocess.call([npm_bin, "--prefix", desktop_dir, "start"])
    except FileNotFoundError:
        print(f"ERROR: No se encontró '{npm_bin}'. Instala Node.js / npm en PATH.", file=sys.stderr)
        return 1


def cmd_legacy(args: argparse.Namespace) -> int:
    orch_dir = str(BASE_DIR / "orchestrator")
    if not Path(orch_dir).is_dir():
        print("El simulador legado (Fases 7-9) no está incluido en la distribución pública.", file=sys.stderr)
        return 1
    if orch_dir not in sys.path:
        sys.path.insert(0, orch_dir)
    sys.argv = ["prometheus_orchestrator.py"] + args.legacy_args
    from prometheus_orchestrator import main as legacy_main  # type: ignore

    legacy_main()
    return 0


def main() -> int:
    # Allow seamless passthrough of flags (e.g. `prometheus.py eval --dry-run`) without requiring `--`
    if len(sys.argv) >= 2 and sys.argv[1] in ("eval", "legacy"):
        cmd = sys.argv[1]
        rest = sys.argv[2:]
        if cmd == "eval":
            return cmd_eval(argparse.Namespace(eval_args=rest))
        return cmd_legacy(argparse.Namespace(legacy_args=rest))

    ap = argparse.ArgumentParser(
        prog="prometheus.py",
        description="Prometheus — Hardware-Adaptive Local LLM Runtime CLI (Zero-Mock)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Inspect real CPU/RAM and select Rama A vs Rama B regime")
    p_probe.add_argument("--model", type=str, default="", help="Optional path to GGUF file")
    p_probe.add_argument("--model-gib", type=float, default=5.67, help="Model size in GiB (default: 5.67 GiB PTQ1_0 27B)")
    p_probe.add_argument("--json", action="store_true", help="Output JSON")
    p_probe.set_defaults(func=cmd_probe)

    p_launch = sub.add_parser("launch", help="Build (or execute with --exec) a verified llama.cpp command")
    p_launch.add_argument("--regime", choices=["rama_a", "rama_b"], default="rama_a")
    p_launch.add_argument("--binary", type=str, required=True, help="Path to llama-completion / llama-speculative-simple / llama-server")
    p_launch.add_argument("--model", type=str, required=True, help="Path to target GGUF model")
    p_launch.add_argument("--draft-model", type=str, default="", help="Optional speculative draft GGUF model")
    p_launch.add_argument("--draft-max", type=int, default=4, help="Max speculative draft tokens k (default: 4)")
    p_launch.add_argument("-t", "--threads", type=int, default=6)
    p_launch.add_argument("-c", "--ctx-size", type=int, default=2048)
    p_launch.add_argument("-p", "--prompt", type=str, default="")
    p_launch.add_argument("-n", "--n-predict", type=int, default=128)
    p_launch.add_argument("--temp", type=float, default=0.0)
    p_launch.add_argument("--no-gdn-replay", dest="gdn_replay", action="store_false", default=True)
    p_launch.add_argument("--no-fuse-tail", dest="fuse_tail", action="store_false", default=True)
    p_launch.add_argument("--profile-ops", action="store_true", help="Enable A4B_PROFILE_OPS=1 per-op profiler")
    p_launch.add_argument("--dip-keep", type=float, default=1.0, help="Rama B DIP_KEEP (default 1.0 = no pruning)")
    p_launch.add_argument("--exec", action="store_true", help="Execute command instead of dry-run printing")
    p_launch.add_argument("extra", nargs="*", help="Additional flags passed after --")
    p_launch.set_defaults(func=cmd_launch)

    p_eval = sub.add_parser("eval", help="Run the model-agnostic 36-item quality harness")
    p_eval.add_argument("eval_args", nargs=argparse.REMAINDER)
    p_eval.set_defaults(func=cmd_eval)

    p_desktop = sub.add_parser("desktop", help="Launch Prometheus OS Desktop Electron UI")
    p_desktop.add_argument("--dry-run", action="store_true", help="Print the desktop launch command without executing")
    p_desktop.set_defaults(func=cmd_desktop)

    p_legacy = sub.add_parser("legacy", help="Run historical Phase 7-9 simulator orchestrator (deprecated)")
    p_legacy.add_argument("legacy_args", nargs=argparse.REMAINDER)
    p_legacy.set_defaults(func=cmd_legacy)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
