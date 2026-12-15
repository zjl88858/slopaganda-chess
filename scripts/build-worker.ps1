$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$cache = Join-Path ([IO.Path]::GetTempPath()) 'slopaganda-ort-1.23.2'
New-Item -ItemType Directory -Force $cache,"$root/bin" | Out-Null
$base = 'https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session'
$headers = @{
    'onnxruntime_c_api.h' = '71125E66180A991D65C9BDBAD4AA20DAAA1F7A48C7A5C0FA5F18F250AC839A02'
    'onnxruntime_ep_c_api.h' = 'B92778F50C36ECDF53D0344E0129A78B306AFED653F81BBA8A9597E3E6E9546F'
}
foreach ($header in $headers.Keys) {
    if (!(Test-Path "$cache/$header") -or (Get-FileHash "$cache/$header").Hash -ne $headers[$header]) {
        Invoke-WebRequest "$base/$header" -OutFile "$cache/$header"
        if ((Get-FileHash "$cache/$header").Hash -ne $headers[$header]) { throw "Bad header checksum: $header" }
    }
}
$gcc = (Get-Command gcc -ErrorAction SilentlyContinue).Source
if (!$gcc) { $gcc = 'C:\msys64\mingw64\bin\gcc.exe' }
$oldPath = $env:Path
try {
    $env:Path = "$(Split-Path $gcc);$oldPath"
    & $gcc -O2 -municode -static -isystem $cache "$root/native/worker.c" -o "$root/bin/nnue-device.exe"
    if ($LASTEXITCODE) { throw 'Windows ML worker build failed' }
} finally { $env:Path = $oldPath }
