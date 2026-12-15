# AMD Ryzen AI 1.8.0.87 from the production WinML 1.8.80.0 x64 release.
# Only the unmodified AMD payload and its notices, not the Microsoft EP shim,
# host runtime, driver, or any machine-specific compiled graphs.
param([string]$Source)
$ErrorActionPreference = 'Stop'
$dir = Join-Path (Split-Path $PSScriptRoot) 'bin/runtime/vitisai'
$files = [ordered]@{
    'dyn_dispatch_core.dll' = 'F0C395D5A7E79DC4F2AA7EFC55D990EFAC865E6E5C7D04ECE35C0D98B5F0F0A5'
    'me_aie4.dll' = '47A427B2FFEDCC66A4D782F7B075FE2B01B5B79F317AE5D29C86151A352EA5B6'
    'onnxruntime_providers_ryzenai.dll' = '8B57F3890D29AE9DD8F5D771492BBE0CC426D99E658917F8F04DBC06DE0C07EB'
    'onnxruntime_vitis_ai_custom_ops.dll' = 'E9E2A3752E3F17811F006EFD39112FB26DBCDBE17B3FF510FB92B06FD0A7BB38'
    'ryzen_mm.dll' = 'A840DB0B41F5021074D7D1885F9EED2A04D69F3012528A9448A193312579C009'
    'waic_inmem.dll' = '0AE3B213FB0763833A34392C7A679EFF54640557AA1A1D85E93F9FF57892D00B'
    'waic_mlir.dll' = '55714F996F621F60DB6BB1656DCAA9A94AFC0772BFA5AF046C6DA72EB4EACBDB'
    'z.dll' = '358C948A12B4AE831F68A858F8085BD71C588FF96268B6100F2318DC29084148'
    'AMD_WINML_0705_Drop_for_MSFT_Third_Party_Notices.pdf' = 'AD5BA3069E9C78E1D4410CE9FE411B6DEAA92112443D56B043B698042E167BD1'
    'third-party.zip' = '57DC1D3DF49EED7813422FC2CC968E26F07DE6B192288609707850F1DBE077B2'
    'onnxruntime_vitisai_ep.dll' = '18EF7F542F74FE33944DAAE6BBD1BEE753C4C3CC607DBC3F69CC09488187E6AE'
}
$license = 'AMD-RyzenAI-EULA-2026.09.txt'
$licenseHash = '9FF9C122E3DA5F5151EB50CC2745F0F1F7589ABA7AEDA987625D5B74F23CA63A'

if (!(Test-Path -LiteralPath $dir)) {
    if (!$Source) {
        $app = Get-AppxPackage 'WindowsWorkload.EP.AMD.VitisAI.Framework.1.8' |
            Where-Object { $_.Architecture -eq 'X64' -and $_.Version -eq '1.8.80.0' } |
            Select-Object -First 1
        if (!$app) { throw 'AMD EP 1.8.80.0 not found. Run package-vitisai.ps1 -Source <ExecutionProvider directory> first.' }
        $Source = Join-Path $app.InstallLocation 'ExecutionProvider'
    }
    $stage = "$dir.$PID.tmp"
    New-Item -ItemType Directory -Path $stage -Force | Out-Null
    try {
        $url = 'https://ryzenai.docs.amd.com/en/latest/licenses.md'
        Invoke-WebRequest -UseBasicParsing $url -OutFile "$stage/licenses.md"
        $md = [IO.File]::ReadAllText("$stage/licenses.md").Replace("`r`n","`n")
        $terms = [regex]::Match($md, '(?s)## AMD End User License Agreement\s+```none\n(.*?)```').Groups[1].Value
        [IO.File]::WriteAllText("$stage/$license", $terms, [Text.UTF8Encoding]::new($false))
        Remove-Item -LiteralPath "$stage/licenses.md"
        if ((Get-FileHash -LiteralPath "$stage/$license").Hash -ne $licenseHash) { throw 'AMD license changed; review before packaging' }
        foreach ($name in $files.Keys) {
            Copy-Item -LiteralPath (Join-Path $Source $name) -Destination $stage
            if ((Get-FileHash -LiteralPath "$stage/$name").Hash -ne $files[$name]) { throw "Unexpected AMD EP file: $name" }
        }
        Move-Item -LiteralPath $stage -Destination $dir
    } finally {
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    }
}

# Revalidate previously staged files and give the ZIP builder an explicit list.
$files[$license] = $licenseHash
foreach ($name in $files.Keys) {
    if ((Get-FileHash -LiteralPath "$dir/$name").Hash -ne $files[$name]) { throw "Unexpected AMD EP file: $name" }
    "runtime/vitisai/$name"
}
