# Build the one-folder Windows app with PyInstaller.
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1 -Clean

param(
    [switch]$Clean,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $root

Write-Host "== Delta Force AI build ==" -ForegroundColor Cyan
Write-Host "root: $root"

if (-not $SkipInstall) {
    Write-Host "`n[1/4] Installing build dependencies..." -ForegroundColor Yellow
    python -m pip install --upgrade pyinstaller | Out-Host
}

Write-Host "`n[2/4] Generating icon..." -ForegroundColor Yellow
python tools/make_icon.py | Out-Host

if ($Clean) {
    Write-Host "`n[3/4] Cleaning build/ and dist/ ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "$root\build", "$root\dist" -ErrorAction SilentlyContinue
} else {
    Write-Host "`n[3/4] Reusing build cache (pass -Clean to wipe it)" -ForegroundColor Yellow
}

Write-Host "`n[4/4] Running PyInstaller (this takes several minutes)..." -ForegroundColor Yellow
python -m PyInstaller --noconfirm app.spec | Out-Host

$exe = Join-Path $root "dist\DeltaForceAI\DeltaForceAI.exe"
if (Test-Path $exe) {
    $size = [math]::Round(((Get-ChildItem "$root\dist\DeltaForceAI" -Recurse -File |
        Measure-Object -Property Length -Sum).Sum / 1GB), 2)
    Write-Host "`nBuild OK: $exe  ($size GB total)" -ForegroundColor Green
    Write-Host "Copy the whole 'dist\DeltaForceAI' folder - the exe alone will not run."
} else {
    Write-Host "`nBuild failed: $exe not found" -ForegroundColor Red
    exit 1
}
