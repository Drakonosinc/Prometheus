# Prometheus — Inferencia Local de LLMs de 27B en Hardware de 8 GiB RAM y 0 VRAM

**Prometheus** es un motor de inferencia e ingeniería de sistemas **agnóstico al modelo** orientado a ejecutar modelos de lenguaje de ~27 mil millones de parámetros (p. ej. `Ternary-Bonsai-2-27B`, `Qwen3.8-27B` o cualquier modelo GGUF equivalente) en hardware de consumo restringido: **CPU x86-64 AVX2 sin GPU (0 VRAM)**, **8 GiB de RAM** y **almacenamiento limitado a 160 MiB/s y 150 IOPS** (emulación fiel de HDD 7200 RPM en KVM/QEMU).

Todas las métricas presentadas abajo distinguen estrictamente entre mediciones reales sobre hardware/VM (`[HW-MEDIDO]`), microbenchmarks nativos en el host (`[HOST-MICROBENCH, SIN VM]`), análisis verificado en código (`[CÓDIGO-VERIFICADO]`) y proyecciones (`[PROYECTADO]`).

---

## 1. Arquitectura de Dos Ramas

El proyecto combina dos regímenes complementarios seleccionados automáticamente según el tamaño del modelo respecto a la RAM física disponible:

| Rama | Modelo / Cuantización | Peso en disco | Régimen físico en 8 GiB RAM | Estado verificado |
| :--- | :--- | :---: | :--- | :--- |
| **Rama A (Residente en RAM)** | `Ternary-Bonsai-2-27B` (`PQ2_0` / `PTQ1_0`) | **6.87 GiB** (`PQ2_0`) / **5.67 GiB** (`PTQ1_0`) | **100% residente en RAM**, limitado por ancho de banda DRAM (`~20–21 GB/s`) + cómputo AVX2 | **Validado `[HW-MEDIDO]`** en A4a-B (`2.34 tok/s` en `PQ2_0`, fusión de cola `-19.5%` en `pp5`, parches A4b listos para VM) |
| **Rama B (Out-of-Core)** | `Qwen3.8-27B` (`Q4_K_M`, o cualquier GGUF > RAM) | **15.33 GiB** (`16.46 GB`) | **Streaming forzado desde disco**, limitado por E/S (`160 MiB/s`, `150 IOPS`) | **Validado `[HW-MEDIDO]`** (`io_uring` `167.9 MB/s`, `7.34×` vs `mmap`) |

---

## 2. Resultados Empíricos Auditados

### 2.1 Entorno de Estrés Reproducible (VM QEMU/KVM — Intel Core i5-10400) `[HW-MEDIDO]`
- **RAM:** `7,953 MB` netos (`-m 8192M`), **0 GPU / 0 VRAM** (`-vga none`), **6 vCPUs pineadas** a núcleos físicos + HugePages de 1 GiB.
- **HDD 7200 RPM emulado:** `160.0 MB/s` secuencial (desviación `0.0%`), `148.9 IOPS` aleatorias 4 KB (`-0.73%`).

### 2.2 Motor `io_uring` vs `mmap` en Out-of-Core (16.46 GB Q4_K_M) `[HW-MEDIDO]`

| Mecanismo | Lectura efectiva | Tiempo 1 pasada (16.5 GB) | Aceleración vs baseline |
| :--- | :---: | :---: | :---: |
| `mmap` estándar (`read_ahead_kb=128`) | `~23.0 MB/s` | `~720 s` (`12 min/tok`) | `1.00×` |
| `mmap` optimizado (`read_ahead_kb=2048`) | `~34.5 MB/s` | `476.4 s` | `1.51×` |
| **MVP `io_uring` (`O_DIRECT` + `mlock`, 2–4 MB, QD=32)** | **`167.9 MB/s`** | **`98.04 s`** | **`7.34×`** |

### 2.3 Rama A — `Ternary-Bonsai-2-27B` en 8 GiB RAM (`A4a-B`) `[HW-MEDIDO]`

1. **Equivalencia sin pérdida `PTQ1_0` ↔ `PQ2_0`:**
   - Comparación exhaustiva sobre los **851 tensores** y los **26,869,760,000 pesos ternarios**: **`0` diferencias** de trits y **`0` diferencias** de escalas FP16.
   - KLD (`PTQ1_0` vs `PQ2_0`): `0.000119 – 0.000341` (`Same top-1 = 99.21 – 99.74%`).
   - Ahorro directo de RAM: **`1.20 GiB`** (`5.67 GiB` vs `6.87 GiB`).
2. **Desglose de velocidad y cuello de botella:**
   - `PQ2_0` (`origin/prism` con `tinyBLAS_PQ2K_AVX`): **`2.34 tok/s`** (`428.05 ms/tok` en `tg32`), `pp4 = 584.9 ms` (`146.2 ms/tok`), `pp5 = 876.3 ms`.
   - **Fusión de cola `A4A_PQ2_FUSE_TAIL=1` (`tools/a4a_ext_sgemm_fusion.patch`):** redujo `PQ2_0 pp5` de `876.27 ms` a **`705.78 ms` (`-19.5%`)**, `pp6` `-13.2%`, `pp7` `-11.0%` eliminando la segunda pasada DRAM de pesos.
   - `PTQ1_0` con PR #250 solo (`vec_dot_ptq1_0_q8_0`, sin kernel tiled): `2.12 tok/s` en `tg32` y escalado lineal `~370–389 ms/tok` en `pp2..pp8` (`1,942.5 ms` en `pp5`).
   - **Techo de memoria en VM:** `T_S0` (grafo sin lectura de pesos) = **`59.43 ms`** en `tg32` / `107.56 ms` en `pp4`; `M_S1_NOVOL` (streaming puro dentro de `ggml`) = **`336.28 ms` (`20.39 GB/s`)**, ya al 87–96% de `bench_pure_read` (`21.14 GB/s` a 6 hilos).

### 2.4 Paquete de Ingeniería `A4b` (AVX2 Tiled + GDN Replay + Profiler + Eval)

1. **`tools/a4b_tinyblas_ptq1_avx.patch` (`PTQ1_0` × `Q8_K` + `tinyBLAS_PTQ1K_AVX`):**
   - Lleva `PTQ1_0` a activaciones `Q8_K` (misma ruta que `PQ2_0`, con fallback automático a `Q8_0` si `ne[0] % 256 != 0`) y añade un kernel GEMM AVX2 tiled con staging alineado de `160 B` y fusión de cola `n % 4` integrada (`A4B_PTQ1_FUSE_TAIL=1`).
   - **Verificado en host nativo i5-10400 (`tools/test_tinyblas_ptq1_host.cpp`) `[HOST-MICROBENCH, SIN VM]`:** **0 mismatches** en 65,536 trits (todos los 256 códigos de byte), **0 diferencias bit a bit** en 318,940 salidas vs `ggml_vec_dot_ptq1_0_q8_K`, y aceleración de **`2.14× – 2.84×`** sobre PR #250 en `n = 4..8` (`ffn_gate` y `ffn_down`, 6 hilos).
2. **`tools/a4b_cpu_gdn_replay.patch` (`LLAMA_GDN_REPLAY_CPU=1`):**
   - Activa bajo opt-in el kernel CPU de *GDN Rollback by Replay*, manteniendo `cache_s` constante en **2 planos (`288 MiB`)** para cualquier `k = 1..31` (ahorra **`432 MiB` de RAM** en `k = 4` y `~567 MiB/ronda` de escrituras DRAM; coste exacto verificado de `149.625 MiB` por ranura `n_rs_seq`: `144.00 MiB` `cache_s` + `5.625 MiB` `cache_r` `[CÓDIGO-VERIFICADO]`).
3. **`tools/a4b_ts0_profiler.patch` (`A4B_PROFILE_OPS=1`):**
   - Perfilador opt-in en microsegundos por `ggml_op` y barreras dentro de `ggml_graph_compute_thread` (cero overhead cuando está desactivado).
4. **`tools/a4b_quality_eval.py`:**
   - Harness autocontenido y **agnóstico al modelo** de **36 ítems deterministas** (12 código Python con ejecución de tests unitarios, 12 razonamiento matemático, 12 JSON estricto bilingüe ES/EN). Soporta cualquier modelo GGUF vía `--server-url` (`/v1/chat/completions`) o `--chat-template auto` en `llama-cli` (presets `chatml|llama3|gemma|mistral|raw`). Auto-test offline: `36/36 (100%)`.

---

## 3. Prometheus OS Desktop (`desktop/`)

Interfaz gráfica local construida en **Electron** con comunicación IPC estricta y sin telemetría externa:
- **Inspección de Hardware y BIOS Boot:** Detección real de CPU/ISA (AVX2/AVX-512), RAM, GPUs y entorno WSL2/QEMU.
- **Instalador OOBE y Escáner de Modelos:** Descubrimiento de modelos GGUF locales (priorizando `PTQ1_0` / `PQ2_0`) y aprovisionamiento de VM/WSL2.
- **Chat Local + Drawer de Telemetría:** Streaming contra `llama-server`, métricas en vivo de latencia/tokens y gestión de sesiones locales.
- **Cierre Limpio (Zero-Leakage):** Apagado coordinado del subsistema invitado y liberación de recursos al cerrar la ventana.

---

## 4. Estructura del Repositorio

```text
Prometheus/
├── LICENSE                         # Licencia MIT
├── README.md                       # Documentación principal y métricas auditadas
├── prometheus.py                   # CLI adaptativo (probe / launch / eval / desktop)
├── common/                         # Utilidades C++ compartidas de runtime
├── core/                           # Motor C++ io_uring O_DIRECT + parches llama.cpp
├── desktop/                        # Aplicación de escritorio Electron (Prometheus OS)
├── infra/
│   ├── cloud-init/                 # Plantillas cloud-init para Debian 12
│   ├── vm/                         # provision.sh, run_vm.sh, stop_vm.sh, verify_environment.sh
│   └── wsl/                        # sync_to_wsl.sh, setup_hugepages.sh, compactadores VHDX
└── tools/
    ├── a4a_ext_sgemm_fusion.patch  # Fusión de cola SGEMM para PQ2_0
    ├── a4b_cpu_gdn_replay.patch    # Opt-in GDN Rollback by Replay en CPU
    ├── a4b_tinyblas_ptq1_avx.patch # Kernel tiled AVX2 PTQ1_0 x Q8_K + fusión de cola
    ├── a4b_ts0_profiler.patch      # Perfilador opt-in por operador (A4B_PROFILE_OPS=1)
    ├── a4b_quality_eval.py         # Harness de calidad agnóstico al modelo (36 ítems)
    ├── generate_a4b_patches.py     # Generador determinista y verificador de parches
    ├── test_tinyblas_ptq1_host.cpp # Verificador bit-a-bit y microbench nativo AVX2
    ├── test_prometheus_cli.py      # Suite de pruebas unitarias del CLI y scripts VM/WSL
    ├── bench_pure_read.c           # Microbenchmark de ancho de banda puro DRAM
    └── bench_cpu_freq.c            # Medición de frecuencia efectiva de CPU bajo carga
```

---

## 5. Guía Rápida de Uso

### Inspección de hardware y lanzamiento de Desktop UI
```bash
python prometheus.py probe
python prometheus.py desktop
```

### Sincronización a WSL2 (ext4 nativo) y gestión de VM
```bash
# Desde el repositorio montado en WSL2:
./infra/wsl/sync_to_wsl.sh ~/prometheus
cd ~/prometheus
./infra/vm/provision.sh     # Solo la primera vez
./infra/vm/run_vm.sh        # Lanzar entorno reproducible 8 GiB RAM / 0 VRAM
```

Al terminar cualquier sesión en la VM:
```bash
./infra/vm/stop_vm.sh
sudo /sbin/fstrim -v /
```
Y desde Windows PowerShell:
```powershell
wsl --shutdown
```

---

## 6. Verificación y Tests

```bash
python -m unittest tools/test_prometheus_cli.py
python tools/a4b_quality_eval.py --dry-run
npm --prefix desktop test
```

---

## 7. Licencia

Distribuido bajo la licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.

---

## 8. Autor

Desarrollado por [Drakonosinc](https://github.com/Drakonosinc)
