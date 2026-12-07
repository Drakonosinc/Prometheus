#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Sincronizador de archivos a filesystem nativo WSL2 (ext4)
# ==============================================================================
# Transfiere el repositorio activo hacia el filesystem nativo de WSL2
# (~/prometheus) sin rutas hardcodeadas, evitando sobrecarga drvfs/9p para QEMU
# y excluyendo por defecto los artefactos .bin heredados (~1.6 GB) salvo que se
# pase --include-bins.
#
# Uso:
#   ./sync_to_wsl.sh [DEST_DIR] [--src PATH] [--include-bins]
# ==============================================================================

set -euo pipefail

DEST_DIR="$HOME/prometheus"
SRC_OVERRIDE="${PROMETHEUS_SRC:-}"
INCLUDE_BINS=0

while [ $# -gt 0 ]; do
    case "$1" in
        --src)
            SRC_OVERRIDE="$2"
            shift 2
            ;;
        --include-bins)
            INCLUDE_BINS=1
            shift
            ;;
        -h|--help)
            echo "Uso: $0 [DEST_DIR] [--src PATH] [--include-bins]"
            exit 0
            ;;
        *)
            DEST_DIR="$1"
            shift
            ;;
    esac
done

# Detectar dinámicamente la raíz del repositorio a partir de este script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "$SRC_OVERRIDE" ]; then
    ROOT_SRC="$(cd "$SRC_OVERRIDE" && pwd)"
elif [ -f "$SCRIPT_DIR/../../README.md" ] && [ -d "$SCRIPT_DIR/../../tools" ]; then
    ROOT_SRC="$(cd "$SCRIPT_DIR/../.." && pwd)"
elif [ -f "$SCRIPT_DIR/README.md" ] && [ -d "$SCRIPT_DIR/tools" ]; then
    ROOT_SRC="$SCRIPT_DIR"
elif [ -f "$PWD/README.md" ] && [ -d "$PWD/tools" ]; then
    ROOT_SRC="$PWD"
else
    echo "[ERROR] No se pudo detectar la raíz del proyecto Prometheus." >&2
    echo "        Ejecuta este script desde el repositorio o usa --src /ruta/a/Prometheus." >&2
    exit 1
fi

if [ "$(realpath "$ROOT_SRC")" = "$(realpath -m "$DEST_DIR")" ]; then
    echo "[ERROR] Origen y destino apuntan al mismo directorio: $ROOT_SRC" >&2
    echo "        Especifica --src /mnt/<unidad>/.../Prometheus o un DEST_DIR distinto." >&2
    exit 1
fi

echo "=== Sincronizando Prometheus hacia filesystem nativo WSL2 ==="
echo "Origen       : $ROOT_SRC"
echo "Destino      : $DEST_DIR"
echo "Incluir .bin : $INCLUDE_BINS"

mkdir -p "$DEST_DIR"

SYNC_DIRS=(common core infra tools orchestrator phases investigations)

if command -v rsync >/dev/null 2>&1; then
    RSYNC_OPTS=(-av --update --exclude='.git/' --exclude='scratch/' --exclude='__pycache__/' --exclude='*.pyc')
    if [ "$INCLUDE_BINS" -eq 0 ]; then
        RSYNC_OPTS+=(--exclude='*.bin')
    fi
    for dir in "${SYNC_DIRS[@]}"; do
        if [ -d "$ROOT_SRC/$dir" ]; then
            echo "[+] Sincronizando $dir/ (rsync)..."
            mkdir -p "$DEST_DIR/$dir"
            rsync "${RSYNC_OPTS[@]}" "$ROOT_SRC/$dir/" "$DEST_DIR/$dir/" >/dev/null
        fi
    done
else
    for dir in "${SYNC_DIRS[@]}"; do
        if [ -d "$ROOT_SRC/$dir" ]; then
            echo "[+] Sincronizando $dir/ (cp)..."
            mkdir -p "$DEST_DIR/$dir"
            cp -ru "$ROOT_SRC/$dir/." "$DEST_DIR/$dir/" 2>/dev/null || cp -r "$ROOT_SRC/$dir/." "$DEST_DIR/$dir/" 2>/dev/null || true
            if [ "$INCLUDE_BINS" -eq 0 ]; then
                find "$DEST_DIR/$dir" -maxdepth 3 -name "*.bin" -delete 2>/dev/null || true
            fi
        fi
    done
fi

# Copiar archivos raíz (documentación y scripts de entrada)
cp -u "$ROOT_SRC"/*.md "$DEST_DIR/" 2>/dev/null || cp "$ROOT_SRC"/*.md "$DEST_DIR/" 2>/dev/null || true
cp -u "$ROOT_SRC"/*.py "$DEST_DIR/" 2>/dev/null || cp "$ROOT_SRC"/*.py "$DEST_DIR/" 2>/dev/null || true

# Configurar enlaces de conveniencia en la raíz de destino
echo "[*] Configurando enlaces de conveniencia en la raíz de destino..."
mkdir -p "$DEST_DIR/cloud-init"
if [ -d "$DEST_DIR/infra/cloud-init" ]; then
    cp -ru "$DEST_DIR/infra/cloud-init/." "$DEST_DIR/cloud-init/" 2>/dev/null || true
fi

ln -sf infra/vm/run_vm.sh "$DEST_DIR/run_vm.sh" 2>/dev/null || true
ln -sf infra/vm/stop_vm.sh "$DEST_DIR/stop_vm.sh" 2>/dev/null || true
ln -sf infra/vm/provision.sh "$DEST_DIR/provision.sh" 2>/dev/null || true
ln -sf infra/vm/ssh_cmd.sh "$DEST_DIR/ssh_cmd.sh" 2>/dev/null || true
ln -sf infra/vm/verify_environment.sh "$DEST_DIR/verify_environment.sh" 2>/dev/null || true
ln -sf infra/wsl/setup_hugepages.sh "$DEST_DIR/setup_hugepages.sh" 2>/dev/null || true
ln -sf infra/wsl/sync_to_wsl.sh "$DEST_DIR/sync_to_wsl.sh" 2>/dev/null || true

# Permisos de ejecución en scripts .sh
find "$DEST_DIR" -maxdepth 4 -name "*.sh" -exec chmod +x {} +

echo ""
echo "¡Sincronización completada con éxito!"
echo "    cd \"$DEST_DIR\" && ./run_vm.sh"
