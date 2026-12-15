param([string]$EvalFile, [switch]$SkipIntel, [switch]$IncludeAMD)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = Split-Path $PSScriptRoot
$bin = Join-Path $root 'bin'
$dist = Join-Path $root 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null

# Package the auto-selecting UCI engine, not the training tools or checkpoints.
$files = @('slopaganda-chess.exe','nnue-device.exe','check-device.cmd',
    'runtime/onnxruntime.dll','runtime/onnxruntime_providers_shared.dll','runtime/DirectML.dll')
$files += Get-ChildItem "$bin/runtime/licenses" -File | ForEach-Object { "runtime/licenses/$($_.Name)" }
$files += Get-ChildItem "$bin/runtime/*" -File -Include 'msvcp140*.dll','vcruntime140*.dll' |
    ForEach-Object { "runtime/$($_.Name)" }
$name = 'slopaganda-chess-win-x64'
if (!$SkipIntel) {
    if (!(Test-Path "$bin/runtime/openvino/onnxruntime_providers_openvino_plugin.dll")) {
        throw 'Missing OpenVINO EP. Run scripts/build.ps1 or specify -SkipIntel.'
    }
    $files += Get-ChildItem "$bin/runtime/openvino" -File | ForEach-Object { "runtime/openvino/$($_.Name)" }
}
if ($IncludeAMD) {
    $files += & "$PSScriptRoot/package-vitisai.ps1"
    $name += if ($SkipIntel) { '-amd' } else { '-intel-amd' }
} elseif ($SkipIntel) {
    $name += '-gpu'
}
if ($EvalFile) {
    $weight = Get-Item -LiteralPath $EvalFile
    if ($weight.Extension -ne '.nnue' -or $weight.PSIsContainer) { throw 'Expected an .nnue file' }
}
$out = Join-Path $dist "$name.zip"
$tmp = "$out.$PID.tmp"
try {
    $zip = [IO.Compression.ZipFile]::Open($tmp, 'Create')
    try {
        foreach ($file in $files) {
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$bin/$file", $file) | Out-Null
        }
        if ($EvalFile) {
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $weight.FullName, $weight.Name) | Out-Null
        }
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $tmp -Destination $out -Force
    Get-Item -LiteralPath $out | Select-Object FullName,Length
} finally {
    Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
}
