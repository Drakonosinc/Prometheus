# Prometheus — Local 27B LLM Inference on 8 GiB RAM and 0 VRAM

[![CI](https://github.com/Drakonosinc/Prometheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Drakonosinc/Prometheus/actions/workflows/ci.yml)

**Prometheus** is an adaptive systems engineering and inference runtime focused on running ~27-billion-parameter language models (benchmarked on `Ternary-Bonsai-2-27B` and `Qwen3.8-27B` GGUFs) on constrained consumer hardware: **x86-64 AVX2 CPU with no GPU (0 VRAM)**, **8 GiB RAM**, and **storage throttled to 160 MiB/s and 150 IOPS** (faithful 7200 RPM HDD emulation in KVM/QEMU).

All metrics reported below strictly distinguish between real measurements on hardware/VM (`[HW-MEASURED]`), native host microbenchmarks (`[HOST-MICROBENCH, NO VM]`), code-verified analysis (`[CODE-VERIFIED]`), and projections (`[PROJECTED]`).

---

## 1. Dual-Branch Architecture

The project combines two complementary execution regimes selected automatically based on model size relative to available physical RAM:

| Branch | Model / Quantization | Disk Size | Physical Regime on 8 GiB RAM | Verified Status |
| :--- | :--- | :---: | :--- | :--- |
| **Branch A (RAM-Resident)** | `Ternary-Bonsai-2-27B` (`PQ2_0` / `PTQ1_0`) | **6.87 GiB** (`PQ2_0`) / **5.67 GiB** (`PTQ1_0`) | **100% RAM-resident**, bound by DRAM bandwidth (`~20–21 GB/s`) + AVX2 compute | **Validated `[HW-MEASURED]`** in A4a-B (`2.34 tok/s` on `PQ2_0`, tail fusion `-19.5%` on `pp5`, A4b patches ready for VM) |
| **Branch B (Out-of-Core)** | `Qwen3.8-27B` (`Q4_K_M`, or any GGUF > RAM) | **15.33 GiB** (`16.46 GB`) | **Forced disk streaming**, bound by storage I/O (`160 MiB/s`, `150 IOPS`) | **Validated `[HW-MEASURED]`** (`io_uring` `167.9 MB/s`, `7.34×` vs `mmap`) |

---

## 2. Audited Empirical Results

### 2.1 Reproducible Stress Environment (QEMU/KVM VM — Intel Core i5-10400) `[HW-MEASURED]`
- **RAM:** `7,953 MB` net (`-m 8192M`), **0 GPU / 0 VRAM** (`-vga none`), **6 vCPUs pinned** to physical cores + 1 GiB HugePages.
- **Emulated 7200 RPM HDD:** `160.0 MB/s` sequential (`0.0%` deviation), `148.9 IOPS` random 4 KB (`-0.73%`).

### 2.2 `io_uring` vs `mmap` Engine in Out-of-Core Mode (16.46 GB Q4_K_M) `[HW-MEASURED]`

| Mechanism | Effective Read Throughput | Single Pass Time (16.5 GB) | Speedup vs Baseline |
| :--- | :---: | :---: | :---: |
| Standard `mmap` (`read_ahead_kb=128`) | `~23.0 MB/s` | `~720 s` (`12 min/tok`) | `1.00×` |
| Tuned `mmap` (`read_ahead_kb=2048`) | `~34.5 MB/s` | `476.4 s` | `1.51×` |
| **`io_uring` MVP (`O_DIRECT` + `mlock`, 2–4 MB, QD=32)** | **`167.9 MB/s`** | **`98.04 s`** | **`7.34×`** |

### 2.3 Branch A — `Ternary-Bonsai-2-27B` on 8 GiB RAM (`A4a-B`) `[HW-MEASURED]`

1. **Lossless Equivalence `PTQ1_0` ↔ `PQ2_0`:**
   - Exhaustive comparison across all **851 tensors** and **26,869,760,000 ternary weights**: **`0` trit differences** and **`0` FP16 scale differences**.
   - KLD (`PTQ1_0` vs `PQ2_0`): `0.000119 – 0.000341` (`Same top-1 = 99.21 – 99.74%`).
   - Direct RAM savings: **`1.20 GiB`** (`5.67 GiB` vs `6.87 GiB`).
2. **Speed Breakdown and Bottleneck Analysis:**
   - `PQ2_0` (`origin/prism` with `tinyBLAS_PQ2K_AVX`): **`2.34 tok/s`** (`428.05 ms/tok` at `tg32`), `pp4 = 584.9 ms` (`146.2 ms/tok`), `pp5 = 876.3 ms`.
   - **Tail fusion `A4A_PQ2_FUSE_TAIL=1` (`tools/a4a_ext_sgemm_fusion.patch`):** reduced `PQ2_0 pp5` from `876.27 ms` to **`705.78 ms` (`-19.5%`)**, `pp6` `-13.2%`, `pp7` `-11.0%` by eliminating the second DRAM weight pass.
   - `PTQ1_0` with PR #250 alone (`vec_dot_ptq1_0_q8_0`, without tiled kernel): `2.12 tok/s` at `tg32` and linear scaling `~370–389 ms/tok` at `pp2..pp8` (`1,942.5 ms` at `pp5`).
   - **VM Memory Ceiling:** `T_S0` (graph without weight reads) = **`59.43 ms`** at `tg32` / `107.56 ms` at `pp4`; `M_S1_NOVOL` (pure streaming inside `ggml`) = **`336.28 ms` (`20.39 GB/s`)**, already at 87–96% of `bench_pure_read` (`21.14 GB/s` across 6 threads).

### 2.4 `A4b` Engineering Package (AVX2 Tiled + GDN Replay + Profiler + Eval)

1. **`tools/a4b_tinyblas_ptq1_avx.patch` (`PTQ1_0` × `Q8_K` + `tinyBLAS_PTQ1K_AVX`):**
   - Moves `PTQ1_0` onto `Q8_K` activations (matching `PQ2_0`, with automatic fallback to `Q8_0` when `ne[0] % 256 != 0`) and adds an AVX2 tiled GEMM kernel with 160 B aligned staging and integrated `n % 4` tail fusion (`A4B_PTQ1_FUSE_TAIL=1`).
   - **Verified on native i5-10400 host (`tools/test_tinyblas_ptq1_host.cpp`) `[HOST-MICROBENCH, NO VM]`:** **0 mismatches** across 65,536 trits (all 256 byte codes), **0 bit-level differences** across 318,940 outputs vs `ggml_vec_dot_ptq1_0_q8_K`, and **`2.14× – 2.84×`** speedup over PR #250 at `n = 4..8` (`ffn_gate` and `ffn_down`, 6 threads).
2. **`tools/a4b_cpu_gdn_replay.patch` (`LLAMA_GDN_REPLAY_CPU=1`):**
   - Opt-in activation of the CPU *GDN Rollback by Replay* kernel, keeping `cache_s` constant at **2 planes (`288 MiB`)** for any `k = 1..31` (saves **`432 MiB` RAM** at `k = 4` and `~567 MiB/round` of DRAM writes; exact verified cost of `149.625 MiB` per `n_rs_seq` slot: `144.00 MiB` `cache_s` + `5.625 MiB` `cache_r` `[CODE-VERIFIED]`).
3. **`tools/a4b_ts0_profiler.patch` (`A4B_PROFILE_OPS=1`):**
   - Opt-in microsecond profiler per `ggml_op` and thread barriers inside `ggml_graph_compute_thread` (zero overhead when disabled).
4. **`tools/a4b_quality_eval.py`:**
   - Self-contained, **model-agnostic** harness of **36 deterministic items** (12 Python coding tasks verified with unit tests, 12 multi-step math problems, 12 bilingual ES/EN strict JSON extractions). Supports any GGUF model via `--server-url` (`/v1/chat/completions`) or `--chat-template auto` in `llama-cli` (`chatml|llama3|gemma|mistral|raw` presets). Offline self-test: `36/36 (100%)`.

---

## 3. Prometheus OS Desktop (`desktop/`)

Local desktop interface built with **Electron**, strict IPC isolation, and zero external telemetry:
- **Hardware Probe & BIOS Boot:** Real inspection of CPU/ISA flags (AVX2/AVX-512), RAM, GPUs, and WSL2/QEMU availability.
- **OOBE Installer & Model Scanner:** Local GGUF discovery (prioritizing `PTQ1_0` / `PQ2_0`) and automated VM/WSL2 provisioning.
- **Local Chat & Telemetry Drawer:** Token streaming against `llama-server`, live latency/throughput metrics, and local session persistence.
- **Zero-Leakage Shutdown:** Coordinated teardown of guest subsystems and resource cleanup on window close.

---

## 4. Repository Structure

```text
Prometheus/
├── LICENSE                         # MIT License
├── THIRD_PARTY_LICENSES.md         # Upstream llama.cpp & PrismML attributions
├── README.md                       # Main documentation and audited metrics
├── prometheus.py                   # Adaptive CLI (probe / launch / eval / desktop)
├── core/                           # C++ io_uring O_DIRECT engine + llama.cpp patches
├── desktop/                        # Electron desktop app (Prometheus OS)
├── infra/
│   ├── cloud-init/                 # Debian 12 cloud-init templates
│   ├── vm/                         # provision.sh, run_vm.sh, stop_vm.sh, verify_environment.sh
│   └── wsl/                        # sync_to_wsl.sh, setup_hugepages.sh, VHDX compactors
└── tools/
    ├── a4a_ext_sgemm_fusion.patch  # SGEMM tail fusion patch for PQ2_0
    ├── a4b_cpu_gdn_replay.patch    # Opt-in GDN Rollback by Replay on CPU
    ├── a4b_tinyblas_ptq1_avx.patch # Tiled AVX2 PTQ1_0 x Q8_K kernel + tail fusion
    ├── a4b_ts0_profiler.patch      # Opt-in per-operator profiler (A4B_PROFILE_OPS=1)
    ├── a4b_quality_eval.py         # Model-agnostic 36-item quality evaluation harness
    ├── generate_a4b_patches.py     # Deterministic patch generator and verifier
    ├── test_tinyblas_ptq1_host.cpp # Bit-exact verifier and native AVX2 microbenchmark
    ├── test_prometheus_cli.py      # Unit test suite for CLI and VM/WSL scripts
    ├── bench_pure_read.c           # Pure DRAM read bandwidth microbenchmark
    └── bench_cpu_freq.c            # Effective CPU frequency measurement under load
```

---

## 5. Quick Start

### Hardware inspection & Desktop UI launch
```bash
# 1. Inspect local CPU/RAM/WSL capabilities
python prometheus.py probe

# 2. Install Desktop UI dependencies (Electron) and launch
npm --prefix desktop install
python prometheus.py desktop
```

*(Optional, Windows)* Create a desktop shortcut (`Prometheus OS.lnk`) with the app icon:
```powershell
powershell -ExecutionPolicy Bypass -File desktop/scripts/create-shortcut.ps1
```

> **Note:** For live model inference, provide a local `.gguf` model and a `llama-server` backend (native binary, attach to an existing server, or provision the 8 GiB VM via the built-in OOBE installer / WSL2). Branch B (`Streaming Disco`) requires `vm.guestBinaryRamaB` compiled with `core/llama_iouring_integration.patch`. If you run Docker Desktop or other WSL2 distributions on the same host, set `vm.shutdownWslOnExit: false` in the desktop config so closing the app only stops the Prometheus VM instead of running `wsl --shutdown`.

> **Current validation scope:** Empirical benchmarks and pass-level validations cover `Ternary-Bonsai-2-27B` (`PQ2_0` / `PTQ1_0`) and `Qwen3.8-27B` (`Q4_K_M`). Automated `LLAMA_IO_URING=1` vs `mmap` token-equivalence regression across additional GGUF architectures is tracked as an active milestone.

### Building from Source (Pinned Upstream Commits)

#### Branch A — AVX2 Ternary (`Ternary-Bonsai-2-27B` / `PTQ1_0` / `GDN Replay`)
```bash
git clone https://github.com/PrismML-Eng/llama.cpp.git llama_prism
cd llama_prism
git checkout d12ca13bb9f2136c8e03bfceccf20b06d115fc52   # origin/prism
git apply /path/to/Prometheus/tools/a4a_ext_sgemm_fusion.patch
git apply /path/to/Prometheus/tools/a4b_tinyblas_ptq1_avx.patch
git apply /path/to/Prometheus/tools/a4b_cpu_gdn_replay.patch
git apply /path/to/Prometheus/tools/a4b_ts0_profiler.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli llama-server llama-bench
```

#### Branch B — Out-of-Core `io_uring` + `O_DIRECT` (Linux x86-64)
Requires `liburing-dev` and `libopenblas-dev`:
```bash
git clone https://github.com/ggml-org/llama.cpp.git llama_iouring
cd llama_iouring
git checkout 0afb805b19e26c719a466145761faabad3af1a74
cp /path/to/Prometheus/core/llama-io-uring.cpp src/llama-io-uring.cpp
cp /path/to/Prometheus/core/llama-io-uring.h   include/llama-io-uring.h
git apply /path/to/Prometheus/core/llama_iouring_integration.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build -j --target llama-completion llama-server
```

### WSL2 sync (native ext4) & VM lifecycle
```bash
# From the repository mounted inside WSL2:
./infra/wsl/sync_to_wsl.sh ~/prometheus
cd ~/prometheus
./infra/vm/provision.sh     # First time only
./infra/vm/run_vm.sh        # Launch reproducible 8 GiB RAM / 0 VRAM environment
```

When shutting down a VM session:
```bash
./infra/vm/stop_vm.sh
sudo /sbin/fstrim -v /
```
And from Windows PowerShell:
```powershell
wsl --shutdown
```

---

## 6. Verification & Tests

```bash
python -m unittest tools/test_prometheus_cli.py
python tools/a4b_quality_eval.py --dry-run
npm --prefix desktop test
```

> **Security note for live evaluation:** Evaluating the `code_python` category against a live model requires `--allow-exec` (e.g., `python tools/a4b_quality_eval.py --server-url http://127.0.0.1:8080 --allow-exec`) and should be run inside an isolated VM or container.

---

## 7. License

Distributed under the **MIT** License. See [LICENSE](LICENSE) for details.

Patches under `core/` target [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `0afb805b1`, `Copyright (c) 2023-2026 The ggml authors`, MIT License), and Branch A patches under `tools/` target PrismML's `llama.cpp` fork (`origin/prism` commit `d12ca13bb9f2136c8e03bfceccf20b06d115fc52`). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full upstream copyright notices and license terms.

---

## 8. Author

Developed by [Drakonosinc](https://github.com/Drakonosinc)
