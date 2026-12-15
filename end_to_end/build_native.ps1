param([string]$Compiler = 'g++.exe')
$ErrorActionPreference = 'Stop'
$Compiler = (Get-Command -Name $Compiler -CommandType Application -ErrorAction Stop).Source
Push-Location $PSScriptRoot
try {
    $common = @('-std=c++11', '-O2', '-ffp-contract=off', '-I', '../src')
    $sources = @('src/gqa_top.cpp', 'src/gemv_top.cpp')
    New-Item -ItemType Directory -Force build | Out-Null
    & $Compiler @common -shared -static-libgcc -static-libstdc++ @sources -o build/qwen3_fpga.dll
    if ($LASTEXITCODE) { throw 'DLL compile failed' }
    & $Compiler @common -static @sources tests/kernels.cpp -o build/kernels.exe
    if ($LASTEXITCODE) { throw 'Kernel reference self-test compile failed' }
    & ./build/kernels.exe
    if ($LASTEXITCODE) { throw 'Kernel reference self-test failed' }
} finally { Pop-Location }
