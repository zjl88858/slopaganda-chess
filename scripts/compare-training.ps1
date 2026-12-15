param(
    [string]$Checkpoint = 'checkpoints/k4residual-00340000.nnue',
    [string]$Out = "runs/compare-$(Get-Date -Format yyyyMMdd-HHmmss)",
    [long[]]$Seeds = @(556655445503, 62002),
    [int]$Games = 1000,
    [int]$Pairs = 192,
    [int]$Threads = 20,
    [long]$OpeningSeed = 12301,
    [string[]]$Common = @('-search', 'nmp', '-depth', '6', '-nodes', '5000',
        '-batch-size', '20', '-lr', '0.0003', '-explore', '0.08', '-opening-candidates', '8'),
    [string[]]$Change = @('-quiet-only')
)

$ErrorActionPreference = 'Stop'
$train = Join-Path $PSScriptRoot '..\bin\train.exe'
$match = Join-Path $PSScriptRoot '..\bin\match.exe'
$Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
if ($Games -lt 1 -or $Pairs -lt 1 -or $Threads -lt 1 -or !$Seeds.Count -or !$Change.Count) {
    throw 'Specify positive games, pairs, threads, at least one seed and a training change.'
}
if (($Common + $Change) -match '^--?(resume|seed|games|out|threads|every)(=|$)') {
    throw 'The script supplies -resume, -seed, -games, -out, -threads and -every to both runs.'
}
if (($Seeds | Sort-Object -Unique | Measure-Object).Count -ne $Seeds.Count) {
    throw 'Use distinct training seeds.'
}
New-Item -Type Directory -Path $Out | Out-Null
Write-Host "Logs and checkpoints: $Out"

for ($i = 0; $i -lt $Seeds.Count; $i++) {
    $seed = $Seeds[$i]
    $models = @{ start = $Checkpoint }
    foreach ($name in 'control', 'candidate') {
        $dir = Join-Path $Out "$seed-$name"
        $options = $Common
        if ($name -eq 'candidate') { $options = $Common + $Change }
        $options += @('-resume', $Checkpoint, '-seed', $seed, '-out', $dir, '-threads', $Threads,
            '-games', $Games, '-every', $Games)
        Write-Host "train $options"
        $options | ConvertTo-Json | Set-Content -LiteralPath "$dir.args.json" -Encoding utf8
        & $train @options | Tee-Object -FilePath "$dir.log" | Where-Object { $_ -match '^(interval:|checkpoint )' }
        if ($LASTEXITCODE) { throw "Training failed: $dir" }
        # An unaligned starting game can produce a second, earlier checkpoint.
        $models[$name] = (Get-ChildItem -LiteralPath $dir -Filter '*.nnue' |
            Sort-Object { [long]($_.BaseName.Split('-')[-1]) } | Select-Object -Last 1).FullName
    }
    # Same openings within each three-way comparison. Different sets across seeds.
    foreach ($pair in @('candidate','control'), @('candidate','start'), @('control','start')) {
        $a, $b = $pair
        $log = Join-Path $Out "$seed-$a-vs-$b.log"
        Write-Host "seed=$seed $a vs $b"
        & $match -a $models[$a] -b $models[$b] -search-a nmp -search-b nmp -depth 6 -nodes 3000 `
            -pairs $Pairs -seed ($OpeningSeed + $i) -threads $Threads -cap 200 |
            Tee-Object -FilePath $log | Where-Object { $_ -match "^(pair $Pairs/$Pairs |A vs B:)" }
        if ($LASTEXITCODE) { throw "Match failed: $log" }
    }
}
