#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?Usage: ./profile_cuda.sh OUTPUT_DIRECTORY [N M TILE VARIANT]}
n=${2:-6000}
m=${3:-6000}
tile=${4:-32}
variant=${5:-cuda_opt}
case "$variant" in cuda_naive|cuda_tile|cuda_opt) ;; *) exit 2;; esac
kernel=tile_wave
if [[ "$variant" == cuda_naive ]]; then kernel=diagonal; fi
mkdir -p "$out"
nsys profile --force-overwrite=true --trace=cuda --output="$out/$variant" "bin/$variant" "$n" "$m" 6 "$tile" >"$out/nsys-run.log" 2>&1
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum "$out/$variant.nsys-rep" >"$out/nsys-stats.txt"
ncu --csv --page raw --kernel-name regex:"$kernel" --launch-skip 2 --launch-count 3 \
    --section SpeedOfLight --section Occupancy bin/"$variant" "$n" "$m" 6 "$tile" \
    >"$out/ncu.csv" 2>"$out/ncu.log"
