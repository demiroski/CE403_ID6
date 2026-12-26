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
# Profile three of the widest launches, not the almost empty first wave.
side=$tile
if [[ "$variant" == cuda_naive ]]; then kernel=diagonal; side=1; fi
small=$(( n < m ? n : m ))
skip=$(( (small + side - 1) / side - 2 ))
if (( skip < 0 )); then skip=0; fi
mkdir -p "$out"
if [[ ${NCU_ONLY:-0} != 1 ]]; then
nsys --version >"$out/tools.txt"
ncu --version >>"$out/tools.txt"
echo "variant=$variant n=$n m=$m id=6 tile=$tile skip=$skip" >>"$out/tools.txt"
root=$out
for trial in 1 2 3 4 5; do
    out=$root
    if (( trial > 1 )); then out="$root/trial$trial"; mkdir -p "$out"; fi
    nsys profile --sample=none --cpuctxsw=none --force-overwrite=true --trace=cuda --output="$out/$variant" "bin/$variant" "$n" "$m" 6 "$tile" >"$out/nsys-run.log" 2>&1
    # Ubuntu packages may put the importer outside the CLI's search path.
    importer=/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter
    if [[ ! -f "$out/$variant.nsys-rep" && -f "$out/$variant.qdstrm" && -x "$importer" ]]; then
        "$importer" --input-file "$out/$variant.qdstrm" --output-file "$out/$variant.nsys-rep" >"$out/import.log"
    fi
    nsys stats --force-export=true --report cuda_api_sum,cuda_gpu_kern_sum "$out/$variant.nsys-rep" >"$out/nsys-stats.txt"
done
out=$root
python3 - "$out" "$variant" > "$out/timeline.csv" <<'PY'
import sqlite3, sys
from pathlib import Path
root = Path(sys.argv[1])
print("trial,kernels,active_ns,span_ns,gap_ns,active_fraction")
for trial in range(1,6):
    folder = root if trial == 1 else root / f"trial{trial}"
    with sqlite3.connect(folder / (sys.argv[2]+".sqlite")) as db:
        count, active, span = db.execute(
            "SELECT count(*), sum(end-start), max(end)-min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        # All kernels in this program use one stream and cannot overlap.
        print(trial,count,active,span,span-active,active/span,sep=",")
PY
fi
ncu --version >"$out/ncu-version.txt"
echo "variant=$variant n=$n m=$m id=6 tile=$tile skip=$skip" >>"$out/ncu-version.txt"
for trial in 1 2 3 4 5; do
    folder=$out
    if (( trial > 1 )); then folder="$out/trial$trial"; mkdir -p "$folder"; fi
    ncu --csv --page raw --kernel-name regex:"$kernel" --launch-skip "$skip" --launch-count 3 \
        --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
        --section WarpStateStats --section SchedulerStats \
        --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
        bin/"$variant" "$n" "$m" 6 "$tile" >"$folder/ncu.csv" 2>"$folder/ncu.log"
done
