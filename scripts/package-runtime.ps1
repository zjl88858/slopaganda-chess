param(
    [string]$Cache = (Join-Path ([IO.Path]::GetTempPath()) 'slopaganda-runtime'),
    [switch]$SkipIntel,
    [string]$VCRedistDir
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$runtime = Join-Path (Split-Path $PSScriptRoot) 'bin/runtime'
$licenses = Join-Path $runtime 'licenses'
New-Item -ItemType Directory -Force $Cache,$licenses | Out-Null

function Get-VerifiedFile($name, $url, $hash) {
    $path = Join-Path $Cache $name
    if ((Test-Path -LiteralPath $path) -and (Get-FileHash -LiteralPath $path).Hash -eq $hash) {
        return $path
    }
    Write-Host "Downloading $name"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$path.$PID.tmp"
        if ((Get-FileHash -LiteralPath "$path.$PID.tmp").Hash -ne $hash) {
            throw "Bad checksum: $name"
        }
        Move-Item -LiteralPath "$path.$PID.tmp" -Destination $path -Force
    } finally {
        Remove-Item -LiteralPath "$path.$PID.tmp" -ErrorAction SilentlyContinue
    }
    return $path
}

function Open-Package($id, $version, $hash) {
    $name = "$id.$version.nupkg"
    $path = Get-VerifiedFile $name "https://api.nuget.org/v3-flatcontainer/$id/$version/$name" $hash
    return [IO.Compression.ZipFile]::OpenRead($path)
}

function Export-Entry($zip, $name, $destination) {
    $entry = $zip.GetEntry($name)
    if (!$entry) { throw "Missing package entry: $name" }
    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destination, $true)
}

# One DirectML-enabled ORT hosts both vendor plugins via the ORT 1.23 C API.
$native = 'runtimes/win-x64/native'
$ort = Open-Package 'microsoft.ml.onnxruntime.directml' '1.24.4' '57E9F11B73437BEF7A309496135D4C1F96B1A8E9DDBA60013FA27BFC1D788681'
try {
    foreach ($dll in 'onnxruntime.dll','onnxruntime_providers_shared.dll') {
        Export-Entry $ort "$native/$dll" "$runtime/$dll"
    }
    Export-Entry $ort 'LICENSE' "$licenses/onnxruntime-LICENSE.txt"
    Export-Entry $ort 'ThirdPartyNotices.txt' "$licenses/onnxruntime-ThirdPartyNotices.txt"
} finally { $ort.Dispose() }

$dml = Open-Package 'microsoft.ai.directml' '1.15.4' '4E7CB7DDCE8CF837A7A75DC029209B520CA0101470FCDF275C1F49736A3615B9'
try {
    Export-Entry $dml 'bin/x64-win/DirectML.dll' "$runtime/DirectML.dll"
    foreach ($name in 'LICENSE.txt','LICENSE-CODE.txt','ThirdPartyNotices.txt') {
        Export-Entry $dml $name "$licenses/DirectML-$name"
    }
} finally { $dml.Dispose() }

if (!$SkipIntel) {
    $dir = Join-Path $runtime 'openvino'
    New-Item -ItemType Directory -Force $dir | Out-Null
    $intel = Open-Package 'intel.ml.onnxruntime.ep.openvino' '1.8.1' '3393C78D385E51490A7264FD272731A2FA7FF45B84C33E37E6104FDEB2A12224'
    try {
        # Preserve the complete private assembly referenced by openvino_runtime.manifest.
        foreach ($entry in $intel.Entries) {
            if ($entry.FullName -eq "$native/$($entry.Name)" -and $entry.Name) {
                Export-Entry $intel $entry.FullName "$dir/$($entry.Name)"
            }
        }
    } finally { $intel.Dispose() }
    $url = 'https://raw.githubusercontent.com/onnxruntime/onnxruntime-ep-openvino/v1.8.1/LICENSE'
    $mit = Get-VerifiedFile 'openvino-ep-v1.8.1-license.txt' $url '778A1886B77E24EC6E0B74872AAF91F8215790B09A0737188D4387B70B0CD51C'
    Copy-Item -LiteralPath $mit -Destination "$dir/LICENSE.txt" -Force
    $notices = @{
        'runtime-third-party-programs.txt' = 'CAF4040A8C3043C9FDC7638CCC61078B40CE623E69E3BCD2BC544AE70A368B2F'
        'onetbb_third-party-programs.txt' = 'B10997CC50652BA6AB365E3BC43E13057681CD4A56533B46171529BD249749F3'
        'onednn_third-party-programs.txt' = 'F1B16991DFE8488F3F5F07CCCBA575C31C91175A9F2C8D9E1569665F86E0B2F6'
    }
    foreach ($name in $notices.Keys) {
        $url = "https://raw.githubusercontent.com/openvinotoolkit/openvino/2026.4.1/licensing/$name"
        $notice = Get-VerifiedFile "openvino-$name" $url $notices[$name]
        Copy-Item -LiteralPath $notice -Destination "$dir/$name" -Force
    }
}

# Optional app-local CRT from the developer's x64 Microsoft.VC*.CRT redist folder.
if ($VCRedistDir) {
    foreach ($dll in 'msvcp140.dll','msvcp140_1.dll','vcruntime140.dll','vcruntime140_1.dll') {
        Copy-Item -LiteralPath (Join-Path $VCRedistDir $dll) -Destination $runtime -Force
    }
}
Copy-Item -LiteralPath "$PSScriptRoot/check-device.cmd" -Destination (Split-Path $runtime) -Force
