param([switch]$CpuOnly, [switch]$SkipIntel, [string]$VCRedistDir)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
try {
    New-Item -ItemType Directory -Force bin | Out-Null
    foreach ($kernel in 'auto','popcnt','avx2','avx-vnni','avx512f','vnni512') {
        $name = if ($kernel -eq 'auto') { 'slopaganda-chess' } else { "slopaganda-chess-$kernel" }
        go build -trimpath -ldflags "-X slopaganda-chess/internal/nnue.Kernel=$kernel" -o "bin/$name.exe" ./cmd/slopaganda-chess
        if ($LASTEXITCODE) { throw "build failed: $kernel" }
    }
    foreach ($tool in 'train','match') {
        go build -trimpath -o "bin/$tool.exe" "./cmd/$tool"
        if ($LASTEXITCODE) { throw "build failed: $tool" }
    }
    if (!$CpuOnly) {
        & "$PSScriptRoot/build-worker.ps1"
        & "$PSScriptRoot/package-runtime.ps1" -SkipIntel:$SkipIntel -VCRedistDir $VCRedistDir
    }
} finally { Pop-Location }
