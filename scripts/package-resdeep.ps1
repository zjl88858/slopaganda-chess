# Self-contained CPU training kit for Colab / Linux x86-64.
param([switch]$Stack)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = Split-Path $PSScriptRoot
$kit, $script, $guide = if ($Stack) {
    'stack', 'train-stack.sh', 'stack-colab.md'
} else {
    'k4resdeep', 'compare-resdeep.sh', 'resdeep-colab.md'
}
$out = Join-Path $root "dist/$kit-linux-amd64.zip"
$tmp = "$out.$PID.tmp"
$stage = Join-Path ([IO.Path]::GetTempPath()) "slop-resdeep-$([guid]::NewGuid())"
$old = $env:GOOS, $env:GOARCH, $env:GOAMD64, $env:CGO_ENABLED
Push-Location $root
try {
    New-Item -ItemType Directory -Path $stage | Out-Null
    New-Item -ItemType Directory -Force -Path dist | Out-Null
    $env:GOOS = 'linux'
    $env:GOARCH = 'amd64'
    $env:GOAMD64 = 'v1'
    $env:CGO_ENABLED = '0'
    foreach ($tool in 'train','match') {
        go build -trimpath -o "$stage/$tool" "./cmd/$tool"
        if ($LASTEXITCODE) { throw "Linux build failed: $tool" }
    }
    $start = 'checkpoints/chinchilla-gen1/k4residual-00400000.nnue'
    if ((Get-FileHash $start).Hash -ne '6403E40DFC4B6786ABEC7D891C9E9DE176134431607473E52F0B248DEF598CB5') {
        throw 'Expected the original 400,000-game K4Residual checkpoint'
    }
    # Normalize the Bash script even when the Windows checkout uses CRLF.
    $text = [IO.File]::ReadAllText("$root/scripts/$script").Replace("`r`n","`n")
    [IO.File]::WriteAllText("$stage/$script", $text, [Text.UTF8Encoding]::new($false))
    $zip = [IO.Compression.ZipFile]::Open($tmp, 'Create')
    try {
        foreach ($tool in 'train','match') {
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$stage/$tool", "bin/$tool") | Out-Null
        }
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$stage/$script", "scripts/$script") | Out-Null
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$root/$start", $start) | Out-Null
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$root/scripts/$guide", 'README.md') | Out-Null
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $tmp -Destination $out -Force
    Get-Item -LiteralPath $out | Select-Object FullName,Length
} finally {
    $env:GOOS, $env:GOARCH, $env:GOAMD64, $env:CGO_ENABLED = $old
    Pop-Location
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
}
