@echo off
setlocal enabledelayedexpansion

:: ==============================================================================
:: Prometheus: Compactador de Disco WSL2 para Windows (Recuperar espacio en C:)
:: ==============================================================================

:: 1. Verificacion y Auto-Elevacion a Administrador (Ventana UAC automatica)
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [*] Solicitando permisos de Administrador para Diskpart...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

title Compactador de Disco WSL2 - Prometheus
color 0b
echo ==============================================================================
echo                PROMETHEUS: COMPACTADOR DE DISCO VIRTUAL WSL2
echo ==============================================================================
echo.

:: 2. Apagar WSL2 limpiamente
echo [*] Apagando el subsistema WSL2 para desbloquear el archivo de disco...
wsl --shutdown
timeout /t 2 >nul

:: 3. Localizar ext4.vhdx de forma inteligente
set "VHDX_PATH="

:: Probar con LOCALAPPDATA
if not defined VHDX_PATH (
    if exist "%LOCALAPPDATA%\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx" (
        set "VHDX_PATH=%LOCALAPPDATA%\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx"
    )
)

:: Probar con USERPROFILE
if not defined VHDX_PATH (
    if exist "%USERPROFILE%\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx" (
        set "VHDX_PATH=%USERPROFILE%\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx"
    )
)

if not defined VHDX_PATH (
    color 0c
    echo [!] ERROR: No se encontro el archivo ext4.vhdx de Ubuntu-22.04.
    echo.
    echo Presiona cualquier tecla para salir...
    pause >nul
    exit /b 1
)

echo [+] Disco detectado:
echo     %VHDX_PATH%
echo.

:: Mostrar tamano antes de compactar
for %%A in ("%VHDX_PATH%") do set "SIZE_BEFORE=%%~zA"
powershell -NoProfile -Command "$s=[math]::round(%SIZE_BEFORE%/1GB, 2); Write-Host \"[*] Tamano actual del disco VHDX: $s GB\" -ForegroundColor Yellow"

echo.
echo [*] Ejecutando compactacion con Diskpart (esto puede demorar entre 10 y 60 segundos)...

set "SCRIPT_FILE=%TEMP%\compact_wsl_diskpart.txt"
(
    echo select vdisk file="%VHDX_PATH%"
    echo attach vdisk readonly
    echo compact vdisk
    echo detach vdisk
    echo exit
) > "%SCRIPT_FILE%"

diskpart /s "%SCRIPT_FILE%"
del "%SCRIPT_FILE%" 2>nul

echo.
for %%B in ("%VHDX_PATH%") do set "SIZE_AFTER=%%~zB"
powershell -NoProfile -Command "& { param($b, $a) $gb=[math]::Round($b/1GB, 2); $ga=[math]::Round($a/1GB, 2); $diff=[math]::Max(0, [math]::Round($gb-$ga, 2)); Write-Host '==============================================================================' -ForegroundColor Green; Write-Host '[+] Compactacion completada con exito!' -ForegroundColor Green; Write-Host ('    Tamano anterior: ' + $gb + ' GB') -ForegroundColor White; Write-Host ('    Tamano actual:   ' + $ga + ' GB') -ForegroundColor White; Write-Host ('    Espacio recuperado en C: ' + $diff + ' GB') -ForegroundColor Cyan; Write-Host '==============================================================================' -ForegroundColor Green }" %SIZE_BEFORE% !SIZE_AFTER!

echo.
echo Presiona cualquier tecla para cerrar esta ventana...
pause >nul
exit /b 0
