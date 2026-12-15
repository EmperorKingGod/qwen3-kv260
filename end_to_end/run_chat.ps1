param(
    [string]$Prompt = '',
    [ValidateRange(1,510)][int]$MaxNew = 32,
    [switch]$Cpu,
    [switch]$NoW8,
    [switch]$Benchmark,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Python = (Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8='1'
    if (Test-Path -LiteralPath 'build/python_deps') {
        $local=(Resolve-Path build/python_deps).Path
        if ($env:PYTHONPATH) { $env:PYTHONPATH=$local+';'+$env:PYTHONPATH }
        else { $env:PYTHONPATH=$local }
    }
    if (!(Test-Path -LiteralPath 'models/qwen3-0.6b/model.safetensors')) {
        throw 'Qwen3 model data is not present. See README.md, section 1.'
    }
    $run=@('chatbot.py','--model-dir','models/qwen3-0.6b','--max-new',[string]$MaxNew)
    if (!$Cpu -and (Test-Path -LiteralPath 'build/qwen3_fpga.dll')) {
        $run+=@('--backend','native','--library','build/qwen3_fpga.dll')
    }
    if (!$NoW8 -and (Test-Path -LiteralPath 'models/qwen3-w8/manifest.json')) {
        $run+=@('--w8-dir','models/qwen3-w8')
    }
    if ($Benchmark) {$run+='--benchmark'}
    if ($Prompt) {$run+=@('--prompt',$Prompt)} else {$run+='--interactive'}
    & $Python @run
    if ($LASTEXITCODE) {throw ('Chat exited with code ' + $LASTEXITCODE)}
} finally { Pop-Location }
