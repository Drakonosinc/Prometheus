#!/usr/bin/env bash
# ==============================================================================
# Prometheus: Detención limpia de la Máquina Virtual QEMU
# ==============================================================================

set -euo pipefail

PID_FILE="qemu.pid"
VM_STOPPED=0

echo "=== Deteniendo Prometheus Research VM ==="

if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        echo "[*] Enviando señal de apagado a proceso QEMU (PID: $PID)..."
        kill "$PID"
        
        # Esperar hasta 15 segundos a que cierre limpiamente
        for i in {1..15}; do
            if ! kill -0 "$PID" 2>/dev/null; then
                echo "[+] VM apagada limpiamente."
                VM_STOPPED=1
                break
            fi
            sleep 1
        done

        if [ "$VM_STOPPED" -eq 0 ]; then
            echo "[!] Forzando detención (SIGKILL)..."
            kill -9 "$PID" 2>/dev/null || true
            VM_STOPPED=1
        fi
    fi
    rm -f "$PID_FILE"
fi

# Fallback si no había pidfile o quedó un proceso huérfano
PIDS=$(pgrep -f "prometheus-disk.qcow2" || true)
if [ -n "$PIDS" ]; then
    echo "[*] Deteniendo procesos QEMU residuales: $PIDS"
    kill $PIDS 2>/dev/null || true
    sleep 2
    kill -9 $PIDS 2>/dev/null || true
    VM_STOPPED=1
fi

if [ "$VM_STOPPED" -eq 1 ]; then
    echo "[+] La máquina virtual ha sido detenida."
else
    echo "[i] No se detectó ninguna instancia de la VM en ejecución."
fi
