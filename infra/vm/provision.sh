#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Script de Aprovisionamiento de VM (Fase 1)
# ==============================================================================
# 1. Valida entorno y prohíbe ejecución en montajes 9p/drvfs (/mnt/c/...)
# 2. Verifica herramientas requeridas (qemu-utils, cloud-image-utils)
# 3. Genera par de claves SSH para acceso desatendido
# 4. Genera imagen ISO de cloud-init (user-data + meta-data)
# 5. Descarga imagen Cloud base de Linux mínimo (Debian 12 Bookworm)
# 6. Crea el disco virtual qcow2 redimensionado a 50GB
# ==============================================================================

set -euo pipefail

FORCE_REINSTALL="${FORCE_REINSTALL:-0}"
for arg in "$@"; do
    case "$arg" in
        -f|--force) FORCE_REINSTALL=1 ;;
    esac
done

# ------------------------------------------------------------------------------
# 1. Validación de Sistema de Archivos (Aislamiento drvfs/9p)
# ------------------------------------------------------------------------------
CURRENT_DIR="$(pwd -P)"
if [[ "$CURRENT_DIR" == /mnt/* ]]; then
    echo "=========================================================================="
    echo "[-] ERROR CRÍTICO: RUTA NO PERMITIDA"
    echo "    Estás ejecutando el aprovisionamiento en un montaje de Windows: $CURRENT_DIR"
    echo ""
    echo "    El puente drvfs/9p introduce sobrecarga e irregularidades de I/O que"
    echo "    destruyen la fidelidad del throttling del HDD mecánico y arruinan los"
    echo "    benchmarks de fio."
    echo ""
    echo "    Por favor, sincroniza y ejecuta este proyecto en el filesystem nativo ext4"
    echo "    de WSL2 ejecutando:"
    echo "        ./sync_to_wsl.sh ~/prometheus"
    echo "        cd ~/prometheus && ./provision.sh"
    echo "=========================================================================="
    exit 1
fi

echo "=== [1/6] Validando dependencias del host WSL2 ==="
MISSING_TOOLS=()
for tool in qemu-img curl; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        MISSING_TOOLS+=("$tool")
    fi
done

# Verificar herramienta para generar ISO de cloud-init
HAS_LOCALDS=0
if command -v cloud-localds >/dev/null 2>&1; then
    HAS_LOCALDS=1
elif ! command -v genisoimage >/dev/null 2>&1 && ! command -v xorriso >/dev/null 2>&1; then
    MISSING_TOOLS+=("cloud-image-utils o genisoimage")
fi

if [ ${#MISSING_TOOLS[@]} -ne 0 ]; then
    echo "[-] Faltan paquetes en WSL2: ${MISSING_TOOLS[*]}"
    echo "    Instálalos con:"
    echo "    sudo apt update && sudo apt install -y qemu-system-x86 qemu-utils cloud-image-utils"
    exit 1
fi
echo "[+] Dependencias de host confirmadas."

# ------------------------------------------------------------------------------
# 2. Generación de Claves SSH
# ------------------------------------------------------------------------------
echo "=== [2/6] Verificando llaves SSH para la VM ==="
SSH_KEY="id_rsa_prometheus"
if [ ! -f "$SSH_KEY" ]; then
    echo "[*] Generando par de claves SSH ($SSH_KEY)..."
    ssh-keygen -t rsa -b 2048 -f "$SSH_KEY" -N "" -C "researcher@prometheus-vm"
    chmod 600 "$SSH_KEY"
    chmod 644 "${SSH_KEY}.pub"
else
    echo "[+] Llave SSH existente encontrada: $SSH_KEY"
fi
SSH_PUB_KEY=$(cat "${SSH_KEY}.pub")

# ------------------------------------------------------------------------------
# 3. Generación de Configuración Cloud-Init
# ------------------------------------------------------------------------------
echo "=== [3/6] Preparando configuración cloud-init ==="
mkdir -p cloud-init

if [ ! -f "cloud-init/user-data.template" ]; then
    echo "[-] Archivo cloud-init/user-data.template no encontrado."
    exit 1
fi

# Reemplazar la variable SSH_PUBLIC_KEY en el template
export SSH_PUBLIC_KEY="$SSH_PUB_KEY"
envsubst '${SSH_PUBLIC_KEY}' < cloud-init/user-data.template > cloud-init/user-data 2>/dev/null || \
awk -v key="$SSH_PUB_KEY" '{gsub(/\$\{SSH_PUBLIC_KEY\}/, key)}1' cloud-init/user-data.template > cloud-init/user-data

if [ ! -f "cloud-init/meta-data" ]; then
    echo "instance-id: prometheus-vm-01" > cloud-init/meta-data
    echo "local-hostname: prometheus-node" >> cloud-init/meta-data
fi

# Generar cidata.iso
echo "[*] Generando cidata.iso..."
if [ "$HAS_LOCALDS" -eq 1 ]; then
    cloud-localds cidata.iso cloud-init/user-data cloud-init/meta-data
elif command -v genisoimage >/dev/null 2>&1; then
    genisoimage -output cidata.iso -volid cidata -joliet -rock cloud-init/user-data cloud-init/meta-data
elif command -v xorriso >/dev/null 2>&1; then
    xorriso -as mkisofs -o cidata.iso -V cidata -J -R cloud-init/user-data cloud-init/meta-data
fi
echo "[+] cidata.iso generada exitosamente."

# ------------------------------------------------------------------------------
# 4. Descarga de Imagen Base Cloud
# ------------------------------------------------------------------------------
echo "=== [4/6] Verificando imagen base Cloud ==="
# Debian 12 (Bookworm) GenericCloud oficial: ultra ligera (~350MB), sin bloatware gráfico
BASE_IMAGE_DIR_URL="https://cloud.debian.org/images/cloud/bookworm/latest"
BASE_IMAGE="debian-12-genericcloud-amd64.qcow2"
BASE_IMAGE_URL="${BASE_IMAGE_DIR_URL}/${BASE_IMAGE}"
BASE_IMAGE_PART="${BASE_IMAGE}.part"

if [ ! -f "$BASE_IMAGE" ]; then
    echo "[*] Descargando imagen oficial de Debian 12 Cloud..."
    rm -f "$BASE_IMAGE_PART" "${BASE_IMAGE}.SHA512SUMS"
    curl -fL --retry 3 --progress-bar -o "$BASE_IMAGE_PART" "$BASE_IMAGE_URL"
    echo "[*] Verificando checksum SHA-512 oficial..."
    curl -fsSL --retry 3 -o "${BASE_IMAGE}.SHA512SUMS" "${BASE_IMAGE_DIR_URL}/SHA512SUMS"
    EXPECTED_SHA=$(awk -v f="$BASE_IMAGE" '$2 == f {print $1; exit}' "${BASE_IMAGE}.SHA512SUMS")
    if [ -z "$EXPECTED_SHA" ]; then
        echo "[-] ERROR: No se encontró $BASE_IMAGE en SHA512SUMS." >&2
        rm -f "$BASE_IMAGE_PART" "${BASE_IMAGE}.SHA512SUMS"
        exit 1
    fi
    if ! echo "${EXPECTED_SHA}  ${BASE_IMAGE_PART}" | sha512sum -c -; then
        echo "[-] ERROR: Checksum SHA-512 inválido para $BASE_IMAGE." >&2
        rm -f "$BASE_IMAGE_PART" "${BASE_IMAGE}.SHA512SUMS"
        exit 1
    fi
    mv -f "$BASE_IMAGE_PART" "$BASE_IMAGE"
    rm -f "${BASE_IMAGE}.SHA512SUMS"
    echo "[+] Descarga y verificación SHA-512 completadas."
else
    echo "[+] Imagen base cacheada encontrada: $BASE_IMAGE"
fi

# ------------------------------------------------------------------------------
# 5. Creación y Redimensionamiento del Disco Virtual
# ------------------------------------------------------------------------------
echo "=== [5/6] Creando disco virtual para la VM ==="
TARGET_DISK="prometheus-disk.qcow2"
TARGET_SIZE_GB="${DISK_SIZE_GB:-50}"

if [ -f "$TARGET_DISK" ] && [ "$FORCE_REINSTALL" -ne 1 ]; then
    echo "[-] ERROR: $TARGET_DISK ya existe. Para evitar pérdida de datos no se sobrescribirá." >&2
    echo "    Si deseas recrearlo desde cero, ejecuta: ./provision.sh --force (o FORCE_REINSTALL=1 ./provision.sh)" >&2
    exit 1
fi

echo "[*] Creando $TARGET_DISK a partir de la imagen base..."
cp --sparse=always "$BASE_IMAGE" "$TARGET_DISK"

echo "[*] Redimensionando $TARGET_DISK a ${TARGET_SIZE_GB}GB..."
qemu-img resize "$TARGET_DISK" "${TARGET_SIZE_GB}G"

VIRT_SIZE=$(qemu-img info "$TARGET_DISK" | grep "virtual size" || true)
echo "[+] Disco virtual listo: $TARGET_DISK"
echo "    $VIRT_SIZE"

# ------------------------------------------------------------------------------
# 6. Resumen
# ------------------------------------------------------------------------------
echo ""
echo "=========================================================================="
echo "=== [6/6] ¡Aprovisionamiento de la VM completado con éxito! ==="
echo "=========================================================================="
echo "Archivos generados en $CURRENT_DIR:"
echo "  - $TARGET_DISK (Disco virtual QCOW2 redimensionado a ${TARGET_SIZE_GB}GB)"
echo "  - cidata.iso (Cloud-init NoCloud para aprovisionar paquetes y usuario)"
echo "  - $SSH_KEY / ${SSH_KEY}.pub (Claves SSH para acceso directo)"
echo ""
echo "Siguiente paso: Iniciar la máquina virtual ejecutando:"
echo "    ./run_vm.sh"
echo "=========================================================================="
