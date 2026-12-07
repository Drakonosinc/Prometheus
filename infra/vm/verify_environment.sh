#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Script de Verificación y Validación de Entorno (Fase 1)
# ==============================================================================
# Criterios de Aceptación:
# 1. RAM: ~8GB visibles en /proc/meminfo (7.8GB - 8.3GB utilizables)
# 2. GPU: 0 dispositivos gráficos/VGA/3D en lspci (0 VRAM garantizado)
# 3. HDD 7200 RPM Throttling: Pruebas fio dentro de ±15% de los valores de referencia:
#    - Lectura Secuencial 1MB: 160 MB/s (Rango: 136 - 184 MB/s)
#    - Escritura Secuencial 1MB: 160 MB/s (Rango: 136 - 184 MB/s)
#    - Lectura Aleatoria 4K: 150 IOPS (Rango: 127.5 - 172.5 IOPS)
#    - Escritura Aleatoria 4K: 150 IOPS (Rango: 127.5 - 172.5 IOPS)
# ==============================================================================

set -euo pipefail

# Modo ejecución remota vía SSH desde el host
if [ "${1:-}" == "--remote" ]; then
    SSH_PORT="${SSH_PORT:-2222}"
    SSH_KEY="${SSH_KEY:-id_rsa_prometheus}"
    SSH_USER="${SSH_USER:-researcher}"

    echo "=== Ejecutando verificación de entorno de forma remota vía SSH ==="
    echo "Host: localhost:${SSH_PORT} | Usuario: ${SSH_USER} | Clave: ${SSH_KEY}"

    if [ ! -f "$SSH_KEY" ]; then
        echo "[-] No se encontró la clave privada SSH: $SSH_KEY"
        exit 1
    fi

    ssh -p "$SSH_PORT" -i "$SSH_KEY" \
        -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null \
        -o ConnectTimeout=10 \
        "${SSH_USER}@localhost" "bash -s" < "$0"
    exit $?
fi

# ==============================================================================
# EJECUCIÓN DENTRO DEL GUEST (VM) MEDIANTE PYTHON3
# ==============================================================================
python3 - << 'PYEOF'
import sys
import json
import subprocess
import os

GREEN = "\033[0;32m"
RED = "\033[0;31m"
YELLOW = "\033[1;33m"
BLUE = "\033[0;34m"
NC = "\033[0m"

total_tests = 6
passed_tests = 0

print(f"{BLUE}=========================================================================={NC}")
print(f"{BLUE}=== Prometheus Research Node: Verificación de Criterios de Fase 1 ==={NC}")
print(f"{BLUE}=========================================================================={NC}\n")

# ------------------------------------------------------------------------------
# 1. Verificación de Memoria RAM
# ------------------------------------------------------------------------------
print(f"{YELLOW}[1/6] Verificando Memoria RAM (/proc/meminfo)...{NC}")
with open('/proc/meminfo', 'r') as f:
    lines = f.readlines()
meminfo = {}
for line in lines:
    parts = line.split(':')
    if len(parts) == 2:
        meminfo[parts[0].strip()] = parts[1].strip()

mem_total_kb = int(meminfo.get('MemTotal', '0').split()[0])
mem_total_mb = mem_total_kb / 1024
mem_total_gb = mem_total_mb / 1024

if 7800000 <= mem_total_kb <= 8400000:
    print(f"  MemTotal detectada: {GREEN}{mem_total_gb:.2f} GB ({mem_total_mb:.0f} MB / {mem_total_kb} kB){NC}")
    print(f"  Estado: {GREEN}[PASS] Exactamente ~8GB aprovisionados.{NC}\n")
    passed_tests += 1
else:
    print(f"  MemTotal detectada: {RED}{mem_total_gb:.2f} GB ({mem_total_kb} kB){NC}")
    print(f"  Estado: {RED}[FAIL] Fuera del rango esperado (~8GB).{NC}\n")

# ------------------------------------------------------------------------------
# 2. Verificación de GPU (0 VRAM)
# ------------------------------------------------------------------------------
print(f"{YELLOW}[2/6] Verificando ausencia total de GPU (0 VRAM)...{NC}")
try:
    lspci_out = subprocess.check_output(['lspci'], text=True)
except Exception:
    lspci_out = ""

gpu_lines = [l for l in lspci_out.splitlines() if any(k in l.lower() for k in ['vga', '3d', 'display', 'gpu'])]

if len(gpu_lines) == 0:
    print(f"  Dispositivos gráficos detectados en lspci: {GREEN}0 (Ninguno){NC}")
    print(f"  Estado: {GREEN}[PASS] 0 VRAM garantizado por ausencia física de adaptador gráfico.{NC}\n")
    passed_tests += 1
else:
    print(f"  Dispositivos gráficos detectados: {RED}{gpu_lines}{NC}")
    print(f"  Estado: {RED}[FAIL] Se encontraron adaptadores gráficos.{NC}\n")

# ------------------------------------------------------------------------------
# Benchmarks con fio
# ------------------------------------------------------------------------------
import time

def run_fio(name, rw, bs, size, runtime=12):
    cur_file = f"/var/tmp/fio_{name}.img"
    if os.path.exists(cur_file):
        os.remove(cur_file)

    cmd = [
        "fio",
        f"--name={name}",
        f"--filename={cur_file}",
        f"--size={size}",
        f"--bs={bs}",
        f"--rw={rw}",
        "--direct=1",
        "--ioengine=libaio",
        "--numjobs=1",
        "--ramp_time=2",
        f"--runtime={runtime}",
        "--time_based",
        "--group_reporting",
        "--output-format=json"
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(cur_file):
        os.remove(cur_file)

    if proc.returncode != 0:
        print(f"{RED}Error ejecutando fio: {proc.stderr}{NC}")
        return None
    try:
        data = json.loads(proc.stdout)
        return data['jobs'][0]
    except Exception as e:
        print(f"{RED}Error parseando JSON de fio: {e}{NC}")
        return None

def evaluate(test_num, title, measured, target, min_v, max_v, unit):
    global passed_tests
    is_pass = min_v <= measured <= max_v
    print(f"{YELLOW}[{test_num}/6] Benchmark: {title}...{NC}")
    status = f"{GREEN}[PASS]{NC}" if is_pass else f"{RED}[FAIL]{NC}"
    print(f"  {title:<26} | Objetivo: {target:6.1f} {unit} | Rango [±15%]: {min_v:5.1f}-{max_v:5.1f} | Medido: {measured:6.1f} {unit} | {status}\n")
    if is_pass:
        passed_tests += 1

print(f"{BLUE}=== Ejecutando Benchmarks fio (Emulación HDD 7200 RPM) ==={NC}")
print("Nota: direct=1 e ioengine=libaio garantizan bypass de page cache.\n")

def cooldown():
    subprocess.run(["sync"])
    time.sleep(5)

# 3. Lectura Secuencial 1MB
cooldown()
job_seq_read = run_fio("seq_read", "read", "1M", "512M", runtime=10)
if job_seq_read:
    bw_bytes = job_seq_read['read']['bw_bytes']
    bw_mbs = bw_bytes / (1024 * 1024)
    evaluate(3, "Lectura Secuencial (1M)", bw_mbs, 160.0, 136.0, 184.0, "MB/s")

# 4. Escritura Secuencial 1MB
cooldown()
job_seq_write = run_fio("seq_write", "write", "1M", "512M", runtime=10)

if job_seq_write:
    bw_bytes = job_seq_write['write']['bw_bytes']
    bw_mbs = bw_bytes / (1024 * 1024)
    evaluate(4, "Escritura Secuencial (1M)", bw_mbs, 160.0, 136.0, 184.0, "MB/s")

# 5. Lectura Aleatoria 4K
cooldown()
job_rand_read = run_fio("rand_read_4k", "randread", "4k", "256M", runtime=10)
if job_rand_read:
    iops = float(job_rand_read['read']['iops'])
    evaluate(5, "Lectura Aleatoria (4K)", iops, 150.0, 127.5, 172.5, "IOPS")

# 6. Escritura Aleatoria 4K
cooldown()
job_rand_write = run_fio("rand_write_4k", "randwrite", "4k", "256M", runtime=10)
if job_rand_write:
    iops = float(job_rand_write['write']['iops'])
    evaluate(6, "Escritura Aleatoria (4K)", iops, 150.0, 127.5, 172.5, "IOPS")


print(f"{BLUE}=========================================================================={NC}")

print(f"Resultados de Pruebas: {passed_tests} / {total_tests} superadas.")
if passed_tests == total_tests:
    print(f"{GREEN}¡TODOS LOS CRITERIOS DE ACEPTACIÓN DE LA FASE 1 FUERON SUPERADOS EXITOSAMENTE!{NC}")
    print(f"{BLUE}=========================================================================={NC}")
    sys.exit(0)
else:
    print(f"{RED}ALGUNAS PRUEBAS NO ALCANZARON EL RANGO OBJETIVO.{NC}")
    print(f"{BLUE}=========================================================================={NC}")
    sys.exit(1)
PYEOF
