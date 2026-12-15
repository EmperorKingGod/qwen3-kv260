param([string]$Python = 'python')
$ErrorActionPreference='Stop'
$Python = (Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8='1'
    $env:OPENBLAS_NUM_THREADS='2'
    & $Python -u -m tools.download_weights models/qwen3-0.6b
    if ($LASTEXITCODE) {throw 'Model download or SHA-256 verification failed'}
    if (!(Test-Path -LiteralPath 'models/qwen3-w8/manifest.json')) {
        & $Python -u -m tools.export_w8 models/qwen3-0.6b models/qwen3-w8
        if ($LASTEXITCODE) {throw 'W8 image export failed'}
    }
    New-Item -ItemType Directory -Force build | Out-Null
    & .\run_chat.ps1 -Python $Python -Prompt 'What is 2 + 3? Answer with a number.' -MaxNew 8 -Benchmark | Tee-Object -FilePath build/windows_demo.log
    if ($LASTEXITCODE) {throw 'Windows demo failed'}
    'PASS: Windows end-to-end startup test'
} finally {Pop-Location}
