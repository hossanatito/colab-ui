<#
.SYNOPSIS
  Adds "GC-Labs" shortcuts to the desktop and Start menu.
.PARAMETER Startup
  Also start the app when you sign in to Windows.
.PARAMETER Destination
  Put the shortcut in this folder only (used by tests).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File install_shortcut.ps1
#>
param([switch]$Startup, [string]$Destination)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"

if (-not (Test-Path $pythonw)) {
    Write-Host "Setting up the app first..."
    & cmd /c "`"$root\run_windows.bat`" --setup-only"
    if ($LASTEXITCODE -ne 0) { throw "Setup failed (run_windows.bat --setup-only)" }
}

$icon = Join-Path $root ".venv\gc-labs.ico"
& (Join-Path $root ".venv\Scripts\python.exe") -m colab_bridge --make-icon $icon
if ($LASTEXITCODE -ne 0) { throw "Couldn't create the icon" }

$shell = New-Object -ComObject WScript.Shell
function New-AppShortcut([string]$folder) {
    $old = Join-Path $folder "Colab-Ollama Bridge.lnk"  # from before the rename
    if (Test-Path $old) { Remove-Item $old }
    $path = Join-Path $folder "GC-Labs.lnk"
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $pythonw
    $s.Arguments = "-m colab_bridge"
    $s.WorkingDirectory = $root
    $s.IconLocation = "$icon,0"
    $s.Description = "Run Ollama on your Google Colab GPU"
    $s.Save()
    Write-Host "Created $path"
}

if ($Destination) {
    New-AppShortcut $Destination
} else {
    New-AppShortcut ([Environment]::GetFolderPath("Desktop"))
    New-AppShortcut ([Environment]::GetFolderPath("Programs"))
    if ($Startup) { New-AppShortcut ([Environment]::GetFolderPath("Startup")) }
}
Write-Host "Done. After updating the app (git pull), run run_windows.bat once to install new libraries."
