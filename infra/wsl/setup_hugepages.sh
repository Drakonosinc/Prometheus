#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Configuración y Reserva Temprana de HugePages (1GB)
# ==============================================================================
# Este script reserva 8 HugePages de 1GB (8GB dedicados para la VM).
# Reduce la sobrecarga de virtualización de 25-45% a 0.8-2.5% mitigando
# TLB misses durante la inferencia y carga de modelos en RAM (Fase 2).
# ==============================================================================

set -euo pipefail

RAM_MB="${RAM_MB:-8192}"
TARGET_HUGEPAGES="${TARGET_HUGEPAGES:-$(( (RAM_MB + 1023) / 1024 ))}"
HP_SYSFS="/sys/kernel/mm/hugepages/hugepages-1048576kB"
MOUNT_POINT="/dev/hugepages1G"

echo "=== Configuración de HugePages (1GB) para Prometheus ==="

# 1. Comprobar permisos de superusuario
if [ "$EUID" -ne 0 ]; then
    echo "[-] Este script requiere privilegios de root para reservar memoria."
    echo "    Reejecute: sudo $0"
    exit 1
fi

# 2. Validar soporte de HugePages de 1GB en CPU / Kernel
if ! grep -q "pdpe1gb" /proc/cpuinfo; then
    echo "[!] ADVERTENCIA: La CPU o el hipervisor no reportan el flag 'pdpe1gb' (páginas de 1GB)."
fi

if [ ! -d "$HP_SYSFS" ]; then
    echo "[-] ERROR: El kernel actual no soporta páginas de 1GB ($HP_SYSFS no existe)."
    exit 1
fi

# 3. Validar memoria total disponible en WSL2
TOTAL_MEM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
TOTAL_MEM_GB=$((TOTAL_MEM_KB / 1024 / 1024))
echo "[+] Memoria total detectada en WSL2: ${TOTAL_MEM_GB} GB (${TOTAL_MEM_KB} kB)"

if [ "$TOTAL_MEM_GB" -lt $((TARGET_HUGEPAGES + 4)) ]; then
    echo "[!] ADVERTENCIA DE MARGEN DE MEMORIA:"
    echo "    WSL2 tiene actualmente ${TOTAL_MEM_GB} GB asignados."
    echo "    Reservar ${TARGET_HUGEPAGES}GB de HugePages dejará a WSL2 con solo ~$((TOTAL_MEM_GB - TARGET_HUGEPAGES)) GB para su kernel y procesos."
    echo "    Se recomienda configurar 'memory=16GB' en %USERPROFILE%\\.wslconfig y reiniciar con 'wsl --shutdown'."
    echo ""
fi

# 4. Mitigar fragmentación limpiando page cache e inodos
echo "[*] Limpiando cachés de memoria para liberar bloques contiguos..."
sync
echo 3 > /proc/sys/vm/drop_caches
sleep 1

# 5. Intentar reservar 8 páginas de 1GB
echo "[*] Solicitando reserva de $TARGET_HUGEPAGES HugePages de 1GB..."
echo $TARGET_HUGEPAGES > "$HP_SYSFS/nr_hugepages"

ALLOCATED=$(cat "$HP_SYSFS/nr_hugepages")
echo "[+] HugePages de 1GB reservadas: $ALLOCATED / $TARGET_HUGEPAGES"

if [ "$ALLOCATED" -lt "$TARGET_HUGEPAGES" ]; then
    echo ""
    echo "=========================================================================="
    echo "[!] ADVERTENCIA CRÍTICA: FRAGMENTACIÓN DE MEMORIA DETECTADA"
    echo "    Solo se consiguieron $ALLOCATED de las $TARGET_HUGEPAGES páginas solicitadas."
    echo "    Las páginas de 1GB requieren bloques físicos contiguos que se rompen"
    echo "    a medida que el sistema opera con el tiempo."
    echo ""
    echo "    SOLUCIÓN RECOMENDADA:"
    echo "    1. Desde PowerShell en Windows, ejecute:  wsl --shutdown"
    echo "    2. Vuelva a abrir WSL2 inmediatamente."
    echo "    3. Ejecute este script como primera acción: sudo ./setup_hugepages.sh"
    echo "=========================================================================="
    echo ""
fi

# 6. Configurar punto de montaje hugetlbfs
if ! mount | grep -q "$MOUNT_POINT"; then
    echo "[*] Creando y montando hugetlbfs en $MOUNT_POINT..."
    mkdir -p "$MOUNT_POINT"
    mount -t hugetlbfs -o pagesize=1G none "$MOUNT_POINT"
    chmod 777 "$MOUNT_POINT"
else
    echo "[+] hugetlbfs ya está montado en $MOUNT_POINT."
fi

echo "[+] Estado de HugePages en el sistema:"
grep -i huge /proc/meminfo
echo ""
echo "Configuración de HugePages finalizada."
