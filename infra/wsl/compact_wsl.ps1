# ==============================================================================
# Prometheus: Compactador de Disco WSL2 para Windows (Recuperar espacio en C:)
# ==============================================================================

# Auto-elevacion a Administrador si no tiene permisos elevados
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[*] Solicitando permisos de Administrador..." -ForegroundColor Yellow
    Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" -Verb RunAs
    exit
}

Clear-Host
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "               PROMETHEUS: COMPACTADOR DE DISCO VIRTUAL WSL2" -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[*] Apagando el subsistema WSL2 para desbloquear el archivo de disco..." -ForegroundColor Yellow
wsl --shutdown
Start-Sleep -Seconds 2

# Buscar ruta de ext4.vhdx
$vhdxPath = "$env:LOCALAPPDATA\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx"
if (-not (Test-Path $vhdxPath)) {
    $vhdxPath = "$env:USERPROFILE\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu22.04LTS_79rhkp1fndgsc\LocalState\ext4.vhdx"
}

if (-not (Test-Path $vhdxPath)) {
    Write-Host "[!] ERROR: No se encontro el archivo ext4.vhdx de Ubuntu-22.04 en la ruta esperada." -ForegroundColor Red
    Read-Host "Presiona Enter para salir"
    exit 1
}

$sizeBeforeBytes = (Get-Item $vhdxPath).Length
$sizeBeforeGB = [math]::Round($sizeBeforeBytes / 1GB, 2)
Write-Host "[+] Disco detectado: $vhdxPath" -ForegroundColor Green
Write-Host "[*] Tamano actual del disco VHDX: $sizeBeforeGB GB" -ForegroundColor Yellow
Write-Host ""
Write-Host "[*] Ejecutando compactacion con Diskpart (esto puede demorar entre 10 y 60 segundos)..." -ForegroundColor Yellow

$diskpartScript = [System.IO.Path]::GetTempFileName()
@"
select vdisk file="$vhdxPath"
attach vdisk readonly
compact vdisk
detach vdisk
"@ | Set-Content -Path $diskpartScript -Encoding ASCII

& diskpart.exe /s $diskpartScript
Remove-Item -Force $diskpartScript -ErrorAction SilentlyContinue

$sizeAfterBytes = (Get-Item $vhdxPath).Length
$sizeAfterGB = [math]::Round($sizeAfterBytes / 1GB, 2)
$diffGB = [math]::Round(($sizeBeforeBytes - $sizeAfterBytes) / 1GB, 2)

Write-Host ""
Write-Host "==============================================================================" -ForegroundColor Green
Write-Host "[+] Compactacion completada con exito!" -ForegroundColor Green
Write-Host "    Tamano anterior: $sizeBeforeGB GB" -ForegroundColor White
Write-Host "    Tamano nuevo:    $sizeAfterGB GB" -ForegroundColor White
Write-Host "    Espacio recuperado en C: $diffGB GB" -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Green
Write-Host ""
Read-Host "Presiona Enter para cerrar esta ventana"
