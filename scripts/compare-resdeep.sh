#!/usr/bin/env bash
# Run from the repository root or the extracted Linux training kit.
set -euo pipefail
profile=${1:-pilot}
out=${2:-runs/k4resdeep-$profile}
stage=${3:-all}
archs=(k4residual k4resdeep16 k4resdeep32 k4resdeep64)
start=checkpoints/chinchilla-gen1/k4residual-00400000.nnue
threads=${THREADS:-$(nproc)}
[[ $threads =~ ^[1-9][0-9]*$ ]] || { echo "Expected THREADS >= 1" >&2; exit 1; }
if ((threads > 20)); then threads=20; fi
timed_threads=$((threads < 12 ? threads : 12))
case $profile in
    pilot) total=2000; step=2000; every=1000; depth=3; nodes=1000 ;;
    full) total=100000; step=10000; every=2000; depth=6; nodes=10000 ;;
    *) echo "Expected pilot or full" >&2; exit 1 ;;
esac
case $stage in
    all|train|compare) ;;
    k4residual|k4resdeep16|k4resdeep32|k4resdeep64) archs=("$stage"); stage=train ;;
    *) echo "Expected all, train, compare or a lowercase architecture name" >&2; exit 1 ;;
esac
echo "6403e40dfc4b6786abec7d891c9e9de176134431607473e52f0b248def598cb5  $start" | sha256sum -c -
mkdir -p "$out"
if [[ -e $out/profile && $(<"$out/profile") != "$profile" ]]; then
    echo "Use separate directories for pilot and full" >&2
    exit 1
fi
echo "$profile" > "$out/profile"

checkpoint() { printf '%s/%s/%s-%08d.nnue' "$out" "$1" "$1" "$2"; }

train_to() {
    local arch=$1 end=$2 from file=$start dir="$out/$1"
    mkdir -p "$dir"
    # Only completed checkpoints are visible: train publishes by atomic rename.
    for ((from=end; from>400000; from-=every)); do
        if [[ -f $(checkpoint "$arch" "$from") ]]; then
            file=$(checkpoint "$arch" "$from")
            break
        fi
    done
    if ((from == end)); then return; fi
    local opts=(-resume "$file" -arch "$arch" -out "$dir" -games "$((end-from))"
        -every "$every" -search nmp -depth "$depth" -nodes "$nodes" -threads "$threads"
        -batch-size 20 -lr 0.0003 -explore 0.05 -explore-plies 16 -opening-candidates 8)
    printf 'train %s\n' "${opts[*]}"
    bin/train "${opts[@]}" | tee "$dir/train-$from.log" | awk '!/^game=/{print; fflush()}'
    test -f "$(checkpoint "$arch" "$end")"
}

# Mark a match complete only when the process exits successfully. Never
# combine partial timed matches across notebook sessions.
measure() {
    local log=$1
    shift
    if [[ ! -f $log ]]; then
        echo "match $*"
        bin/match "$@" > "$log.tmp"
        mv "$log.tmp" "$log"
    fi
    echo "$log"
    grep -E "^(holdout|A vs B:|[AB]:|pair $pairs/$pairs )" "$log"
}

compare_at() {
    local end=$1 dir="$out/eval-$1" pairs=128 arch
    local nets=()
    mkdir -p "$dir"
    for arch in "${archs[@]}"; do
        nets+=("$(checkpoint "$arch" "$end")")
        test -f "${nets[-1]}" || { echo "Missing ${nets[-1]}" >&2; exit 1; }
    done
    if [[ $profile == pilot ]]; then pairs=256
    elif ((end == 400000+total)); then pairs=512
    fi
    measure "$dir/holdout.log" -a "$start" -holdout 384 -seed 23002 -opening 16 \
        -search-a nmp -nodes 3000 -threads "$threads" -cap 400 "${nets[@]}"
    local i ref opponent args
    for i in "${!archs[@]}"; do
        ref=${nets[0]}; opponent=k4residual
        if ((i == 0)); then ref=$start; opponent=start; fi
        args=(-a "${nets[i]}" -b "$ref" -search-a nmp -search-b nmp -cap 200
            -pairs "$pairs" -opening 16 -seed "$((23001+(end-400000)/step-1))")
        measure "$dir/${archs[i]}-vs-$opponent-nodes.log" "${args[@]}" -nodes 3000 -threads "$threads"
        measure "$dir/${archs[i]}-vs-$opponent-time.log" "${args[@]}" -movetime 3ms -threads "$timed_threads"
    done
}

for ((end=400000+step; end<=400000+total; end+=step)); do
    if [[ $stage != compare ]]; then
        for arch in "${archs[@]}"; do train_to "$arch" "$end"; done
    fi
    if [[ $stage != train ]]; then compare_at "$end"; fi
done
