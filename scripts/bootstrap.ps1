<#
.SYNOPSIS
    Fast, filesystem-aware bootstrap installer for BURG Q on Windows.
.DESCRIPTION
    Automatically detects slow FAT32/exFAT/removable drives and places the Python venv
    on an NTFS SSD (%LOCALAPPDATA%\burgq-venv) with uv hardlinks enabled.
#>
param(
    [ValidateSet("minimal", "all")]
    [string]$Profile = "all",
    [string]$PythonVersion = "3.13"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$DriveLetter = ($RepoRoot.Path.Substring(0, 1))
$Vol = Get-Volume -DriveLetter $DriveLetter -ErrorAction SilentlyContinue

if ($Vol -and ($Vol.FileSystem -in @("FAT32", "exFAT") -or $Vol.DriveType -eq "Removable")) {
    $VenvDir = Join-Path $env:LOCALAPPDATA "burgq-venv"
    Write-Host "[BURG Q] Drive ${DriveLetter}: is $($Vol.FileSystem) ($($Vol.DriveType)); placing venv on NTFS SSD: $VenvDir"
} else {
    $VenvDir = Join-Path $RepoRoot ".venv"
    Write-Host "[BURG Q] Using local venv: $VenvDir"
}

$env:UV_LINK_MODE = "hardlink"
if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    uv venv --python $PythonVersion $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$Extras = if ($Profile -eq "minimal") {
    @("maturin", "pytest", "numpy", "pyyaml", "click", "torch")
} else {
    @("maturin", "pytest", "numpy", "scipy", "scikit-learn", "pyyaml", "click", "torch", "qdk", "qsharp", "qiskit", "qiskit-ibm-runtime", "qiskit-qasm3-import")
}

Write-Host "[BURG Q] Installing profile '$Profile' via uv (--no-compile)..."
uv pip install --python (Join-Path $VenvDir "Scripts\python.exe") --no-compile @Extras
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$RustBin = Join-Path $env:USERPROFILE ".rustup\toolchains\stable-x86_64-pc-windows-msvc\bin"
if (Test-Path (Join-Path $RustBin "cargo.exe")) {
    $env:PATH = "$RustBin;$(Join-Path $VenvDir 'Scripts');$env:PATH"
    $env:RUSTC = Join-Path $RustBin "rustc.exe"
}
$env:VIRTUAL_ENV = $VenvDir

Set-Location $RepoRoot
Write-Host "[BURG Q] Building native Rust extension (_burgq_core) in release mode..."
& (Join-Path $VenvDir "Scripts\maturin.exe") develop --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[BURG Q] Ready! Run: & '$VenvDir\Scripts\burgq.exe' doctor"
