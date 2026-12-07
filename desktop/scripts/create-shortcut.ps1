param(
    [string]$OutputDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$DesktopDir = Join-Path $RepoRoot "desktop"
$ElectronExe = Join-Path $DesktopDir "node_modules\electron\dist\electron.exe"
$IconIco = Join-Path $DesktopDir "assets\icon.ico"

if (-not (Test-Path $ElectronExe)) {
    throw "Electron binary not found at $ElectronExe. Run 'npm.cmd --prefix desktop install' first."
}

$ShortcutPath = Join-Path $OutputDir "Prometheus OS.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $ElectronExe
$Shortcut.Arguments = "`"$DesktopDir`""
$Shortcut.WorkingDirectory = $RepoRoot
$Shortcut.Description = "Prometheus OS - Local AI Inference Operating System"
$Shortcut.WindowStyle = 1
if (Test-Path $IconIco) {
    $Shortcut.IconLocation = "$IconIco,0"
}
$Shortcut.Save()

Write-Output "Created shortcut: $ShortcutPath"
