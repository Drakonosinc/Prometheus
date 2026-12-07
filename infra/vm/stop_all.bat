@echo off
:: ==============================================================================
:: Prometheus: Apagado Total de Recursos (VM QEMU + fstrim + WSL2 Shutdown)
:: ==============================================================================

echo === Deteniendo entorno Prometheus al 100% ===
echo [*] Deteniendo Maquina Virtual QEMU...
wsl bash -c "cd ~/prometheus && ./stop_vm.sh" 2>nul

echo [*] Ejecutando fstrim en WSL2 para liberar espacio...
wsl sudo /sbin/fstrim -v / 2>nul

echo [*] Apagando el subsistema WSL2 (liberando VmmemWSL de la RAM)...
wsl --shutdown

echo [+] Entorno completamente apagado. VmmemWSL liberado al 100%.
timeout /t 3 >nul
