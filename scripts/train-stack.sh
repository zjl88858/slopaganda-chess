#!/usr/bin/env bash
# One branch at a time. The target is relative to that branch's starting point.
set -euo pipefail
usage() {
    echo "Usage: bash scripts/train-stack.sh S1|S2|S3|L1|L2|L3|K4Residual target-games [output-root]" >&2
    exit 2
}
(( $# == 2 || $# == 3 )) || usage
arch=${1,,}
target=$2
[[ $target =~ ^[1-9][0-9]{0,7}$ ]] || usage
dir="${3:-runs/stack}/$arch"
threads=${THREADS:-$(nproc)}
[[ $threads =~ ^[1-9][0-9]*$ ]] || { echo "Expected THREADS >= 1" >&2; exit 2; }
if ((threads > 20)); then threads=20; fi

case $arch in
    s[123])
        base=0
        init=(-seed 5668)
        opts=(-lr 0.003 -explore 0.2 -layer-stats)
        ;;
    l[123]|k4residual)
        base=400000
        start=checkpoints/chinchilla-gen1/k4residual-00400000.nnue
        echo "6403e40dfc4b6786abec7d891c9e9de176134431607473e52f0b248def598cb5  $start" | sha256sum -c -
        init=(-resume "$start")
        opts=(-lr 0.0003 -explore 0.05 -explore-plies 16 -opening-candidates 8)
        if [[ $arch != k4residual ]]; then
            opts+=(-lr-extra 0.0006 -lr-hidden 0.0015 -lr-readout 0.0006 -layer-stats)
        fi
        ;;
    *) usage ;;
esac

end=$((base + target))
mkdir -p "$dir"
from=$base
for file in "$dir/$arch"-*.nnue; do
    [[ -f $file && ${file##*/} =~ ^${arch}-([0-9]{8,})\.nnue$ ]] || continue
    games=$((10#${BASH_REMATCH[1]}))
    if ((games > from)); then
        from=$games
        init=(-resume "$file")
    fi
done
if ((from >= end)); then
    echo "$arch: already at $from games (target $end)"
    exit 0
fi
args=(-arch "$arch" "${init[@]}" -out "$dir" -games "$((end-from))" -every 1000
    -threads "$threads" -batch-size 20 -search nmp -depth 3 -nodes 1000 "${opts[@]}")
{
    printf '%q ' bin/train "${args[@]}"
    printf '\n'
    bin/train "${args[@]}"
} | tee -a "$dir/train.log" | awk '!/^game=/{print; fflush()}'
printf -v checkpoint '%s/%s-%08d.nnue' "$dir" "$arch" "$end"
test -f "$checkpoint"
