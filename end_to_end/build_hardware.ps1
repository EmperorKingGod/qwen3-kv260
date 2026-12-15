param(
    [Parameter(Mandatory)][string]$Scratch,
    [string]$VitisRun = 'vitis-run.bat',
    [string]$Vivado = 'vivado.bat',
    [switch]$Cosim,
    [switch]$Bitstream,
    [switch]$NoBlockDesign
)
$ErrorActionPreference='Stop'
if ($Bitstream -and $NoBlockDesign) {throw 'Bitstream requires a block design'}
if ($Scratch.Length -gt 30 -or $Scratch -notmatch '^[a-zA-Z]:\\[a-zA-Z0-9_.\\-]+$') {
    throw 'Use a short, ASCII, absolute build path such as C:\qwenkv'
}
if (Test-Path -LiteralPath $Scratch) {throw 'Choose a fresh scratch folder; existing output will not be overwritten'}
$VitisRun = (Get-Command -Name $VitisRun -CommandType Application -ErrorAction Stop).Source
if (!$NoBlockDesign) {
    $Vivado = (Get-Command -Name $Vivado -CommandType Application -ErrorAction Stop).Source
}
New-Item -ItemType Directory $Scratch | Out-Null
foreach ($folder in 'src','tests','hls') {Copy-Item -Recurse (Join-Path $PSScriptRoot $folder) $Scratch}
$shared = Join-Path $PSScriptRoot '../src'
foreach ($header in 'decode_attention.h','decode_attention_packed.h','decode_attention_packed_core.h') {
    Copy-Item -LiteralPath (Join-Path $shared $header) -Destination (Join-Path $Scratch 'src')
}
Push-Location $Scratch
try {
    $env:ACCEL_SYNTH='1'
    $env:ACCEL_COSIM=[string][int][bool]$Cosim
    foreach($ip in 'gqa','gemv') {
        $env:ACCEL_IP=$ip
        & $VitisRun --mode hls --tcl hls/run_accel.tcl
        if($LASTEXITCODE){throw "$ip HLS failed"}
    }
    if(!$NoBlockDesign) {
        $env:ACCEL_BITSTREAM=[string][int][bool]$Bitstream
        & $vivado -mode batch -source hls/build_overlay.tcl -nolog -nojournal
        if($LASTEXITCODE){throw 'Vivado design failed'}
    }
    Write-Output "Verified build commands finished. Outputs: $Scratch\build"
} finally {Pop-Location}
