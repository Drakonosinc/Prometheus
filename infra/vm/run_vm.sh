#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Lanzador de Máquina Virtual QEMU/KVM (Fase 1)
# ==============================================================================
# Especificaciones de la VM:
# - RAM: 8192MB (8GB)
# - GPU: Ninguna (0 VRAM garantizado por ausencia de adaptadores de video)
# - CPU: 4 núcleos modo host con aceleración KVM
# - Disco: Virtio throttled emulando HDD 7200 RPM real (Pool unificado)
# - Red: Virtio con redirección de puerto SSH (localhost:2222 -> guest:22)
# ==============================================================================

set -euo pipefail

CURRENT_DIR="$(pwd -P)"
if [[ "$CURRENT_DIR" == /mnt/* ]]; then
    echo "=========================================================================="
    echo "[-] ERROR CRÍTICO: RUTA NO PERMITIDA"
    echo "    Estás intentando ejecutar la VM en una ruta montada de Windows: $CURRENT_DIR"
    echo "    El puente drvfs/9p degradará el rendimiento y distorsionará el throttling."
    echo "    Ejecuta este script desde el home nativo de WSL2 (ej. ~/prometheus/)."
    echo "=========================================================================="
    exit 1
fi

DISK_IMAGE="prometheus-disk.qcow2"
CIDATA_ISO="cidata.iso"
SSH_PORT="${SSH_PORT:-2222}"
API_PORT="${API_PORT:-8080}"
RAM_MB="${RAM_MB:-8192}"
VCPU_CORES="${VCPU_CORES:-6}"
ENABLE_HUGEPAGES="${ENABLE_HUGEPAGES:-0}"
THROTTLE_ENABLED="${THROTTLE_ENABLED:-1}"
VCPU_PINNING="${VCPU_PINNING:-}"
SECONDARY_DISK="${SECONDARY_DISK:-/mnt/f/prometheus_storage/channel2_hdd.bin}"

# Validar existencia de archivos
if [ ! -f "$DISK_IMAGE" ]; then
    echo "[-] No se encontró el disco $DISK_IMAGE."
    echo "    Ejecuta primero: ./provision.sh"
    exit 1
fi

# Validar soporte de KVM
KVM_ARGS=()
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
    echo "[+] Aceleración KVM detectada y accesible (/dev/kvm)."
    KVM_ARGS=(-enable-kvm -cpu host)
else
    echo "[!] ADVERTENCIA: /dev/kvm no es accesible. Usando emulación TCG (muy lenta)."
    echo "    Verifica virtualización anidada en Windows y .wslconfig."
    KVM_ARGS=(-cpu max)
fi

# Configuración de memoria (Normal vs HugePages 1GB para Fase 2)
MEM_ARGS=()
if [ "$ENABLE_HUGEPAGES" -eq 1 ]; then
    echo "[+] Modo HugePages (1GB) ACTIVADO (Fase 2)."
    if [ ! -d "/dev/hugepages1G" ]; then
        echo "[-] ERROR: /dev/hugepages1G no existe. Ejecuta primero: sudo ./setup_hugepages.sh"
        exit 1
    fi
    MEM_ARGS=(
        -m "${RAM_MB}M"
        -object "memory-backend-file,id=mem0,size=${RAM_MB}M,mem-path=/dev/hugepages1G,prealloc=on,share=on"
        -numa node,memdev=mem0
    )
else
    MEM_ARGS=(-m "${RAM_MB}M")
fi

# ==============================================================================
# Parámetros de Throttling del HDD 7200 RPM (Pool Único / Brazo Actuador Mecánico)
# ==============================================================================
# bps-total: 160 MB/s sostenidos (167772160 Bytes/s)
# iops-total: 150 IOPS sostenidas compartidas entre lectura y escritura
# iops-total-max: 200 IOPS burst transitorio (emulación de DRAM caché de disco)
# iops-total-max-length: 1 segundo de duración máxima de burst
# cache=none,aio=threads: Saltea page cache del host (O_DIRECT) con pool de threads
# ==============================================================================
BPS_TOTAL="${BPS_TOTAL:-${THROTTLE_BPS:-167772160}}"
IOPS_TOTAL="${IOPS_TOTAL:-${THROTTLE_IOPS:-150}}"
IOPS_MAX="${THROTTLE_IOPS_MAX:-200}"
IOPS_BURST_SEC="${THROTTLE_BURST_SEC:-1}"

THROTTLE_OPTS=""
if [ "$THROTTLE_ENABLED" -eq 1 ]; then
    THROTTLE_OPTS=",throttling.bps-total=${BPS_TOTAL},throttling.iops-total=${IOPS_TOTAL},throttling.iops-total-max=${IOPS_MAX},throttling.iops-total-max-length=${IOPS_BURST_SEC}"
fi

DRIVE_ARGS=(
    -drive "file=${DISK_IMAGE},if=none,id=drive0,format=qcow2,cache=none,aio=threads${THROTTLE_OPTS}"
    -device "virtio-blk-pci,drive=drive0,id=disk0"
)

if [ -n "$SECONDARY_DISK" ] && [ -f "$SECONDARY_DISK" ]; then
    echo "[+] Canal 2 Secundario (HDD F:) detectado: $SECONDARY_DISK"
    DRIVE_ARGS+=(
        -drive "file=${SECONDARY_DISK},if=none,id=drive1,format=raw,cache=none,aio=threads${THROTTLE_OPTS}"
        -device "virtio-blk-pci,drive=drive1,id=disk1"
    )
fi



# Agregar cidata.iso si existe (necesario para el primer boot y cloud-init)
CIDATA_ARGS=()
if [ -f "$CIDATA_ISO" ]; then
    CIDATA_ARGS=(
        -drive "file=${CIDATA_ISO},if=none,id=cidata_drive,format=raw,readonly=on"
        -device "virtio-blk-pci,drive=cidata_drive,id=cidata_disk"
    )
fi

# ==============================================================================
# Gráficos y Consola: 0 VRAM / Ausencia Absoluta de GPU
# ==============================================================================
# -vga none: Desactiva por completo cualquier controlador VGA/gráfico emulado
DAEMON="${DAEMON:-0}"
PID_FILE="qemu.pid"

if [ "$DAEMON" -eq 1 ]; then
    echo "[*] Ejecutando en segundo plano (Modo Daemon). Logs en vm_serial.log..."
    GRAPHICS_ARGS=(
        -vga none
        -display none
        -serial file:vm_serial.log
        -daemonize
        -pidfile "$PID_FILE"
        -monitor unix:monitor.sock,server,nowait
    )
else
    GRAPHICS_ARGS=(
        -vga none
        -nographic
        -display none
        -serial mon:stdio
    )
fi



# Configuración de Red con redirección de SSH y API opcional (loopback only)
NET_FWD="hostfwd=tcp:127.0.0.1:${SSH_PORT}-:22"
if [ "$API_PORT" != "0" ] && [ -n "$API_PORT" ]; then
    NET_FWD="${NET_FWD},hostfwd=tcp:127.0.0.1:${API_PORT}-:8080"
fi
NET_ARGS=(
    -netdev "user,id=net0,${NET_FWD}"
    -device "virtio-net-pci,netdev=net0,id=nic0"
)

# Wrapper de Pinning de vCPU si está configurado (Fase 2)
CMD_PREFIX=()
if [ -n "$VCPU_PINNING" ]; then
    echo "[+] vCPU Pinning ACTIVADO: afinidad ligada a núcleos host [$VCPU_PINNING]"
    CMD_PREFIX=(taskset -c "$VCPU_PINNING")
fi

echo "=========================================================================="
echo "=== Iniciando Prometheus Research VM (QEMU/KVM) ==="
echo "=========================================================================="
echo "RAM          : ${RAM_MB} MB"
echo "GPU / VRAM   : Ninguna (0 VRAM garantizado, -vga none)"
echo "CPU          : ${VCPU_CORES} vCPUs (modo host KVM)"
if [ "$THROTTLE_ENABLED" -eq 1 ]; then
    echo "HDD Throttle : bps-total=${BPS_TOTAL}, iops-total=${IOPS_TOTAL} (Burst=${IOPS_MAX})"
else
    echo "HDD Throttle : DESACTIVADO (THROTTLE_ENABLED=0)"
fi
echo "SSH Port     : 127.0.0.1:${SSH_PORT} -> guest:22 (key-only, user: researcher)"
if [ "$API_PORT" != "0" ] && [ -n "$API_PORT" ]; then
    echo "API Port     : 127.0.0.1:${API_PORT} -> guest:8080"
fi
echo "Consola      : Serie interactiva adjunta a la terminal."
echo "Para salir   : Presiona Ctrl+A y luego X para terminar QEMU."
echo "=========================================================================="
echo ""

exec "${CMD_PREFIX[@]}" qemu-system-x86_64 \
    "${KVM_ARGS[@]}" \
    -smp "$VCPU_CORES" \
    "${MEM_ARGS[@]}" \
    "${DRIVE_ARGS[@]}" \
    "${CIDATA_ARGS[@]}" \
    "${GRAPHICS_ARGS[@]}" \
    "${NET_ARGS[@]}"
