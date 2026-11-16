# Build StepDaddy in release mode and install it to %LOCALAPPDATA%\Programs\StepDaddy.
# The GNU Rust toolchain needs MinGW's dlltool/as on PATH (installed via winget: BrechtSanders.WinLibs.POSIX.UCRT).
$ErrorActionPreference = "Stop"
$mingw = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Directory -Filter "BrechtSanders.WinLibs*" | Select-Object -First 1
$env:PATH = "$env:USERPROFILE\.cargo\bin;$($mingw.FullName)\mingw64\bin;$env:PATH"
Set-Location $PSScriptRoot
cargo build --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Get-Process stepdaddy -ErrorAction SilentlyContinue | Stop-Process -Force
$dir = "$env:LOCALAPPDATA\Programs\StepDaddy"
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item "target\release\stepdaddy.exe" "$dir\stepdaddy.exe" -Force
Write-Host "Installed to $dir\stepdaddy.exe"
