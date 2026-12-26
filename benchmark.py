#!/usr/bin/env python3
"""Run each configuration five times, checking every output against sequential."""
import argparse
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys

from verify import result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", default=6000, type=int)
    parser.add_argument("--m", default=6000, type=int)
    parser.add_argument("--cores", default=os.cpu_count(), type=int,
                        help="Available physical CPU cores")
    parser.add_argument("--mode", choices=("omp", "cpu", "gpu", "all", "check-model"), default="all")
    args = parser.parse_args()
    if min(args.n, args.m, args.cores) < 1:
        parser.error("N, M and cores must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    n, m = args.n, args.m
    mpi = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    levels = [1]
    while levels[-1] * 2 <= args.cores:
        levels.append(levels[-1] * 2)
    if levels[-1] != args.cores:
        levels.append(args.cores)
    gpu = args.mode in ("gpu", "all")

    def metadata(command):
        try:
            return subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT).stdout.strip()
        except FileNotFoundError:
            return "Unavailable"

    cpu = metadata(["lscpu"])
    if "Model name:" not in cpu and Path("/proc/cpuinfo").exists():
        description = Path("/proc/cpuinfo").read_text()
        model = re.search(r"^model name\s*:\s*(.+)$", description, re.MULTILINE)
        if model:
            cpu += "\nModel name: " + model.group(1)

    hardware = {
        "launcher": mpi, "affinity": sorted(os.sched_getaffinity(0)), "system": platform.platform(), "logical_cpus": os.cpu_count(),
        "requested_cores": args.cores, "cpu": cpu,
        "system_memory": metadata(["free", "-h"]),
        "gpu": metadata(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"]),
        "compiler": metadata(shlex.split(os.environ.get("CXX", "g++")) + ["--version"]),
        "mpi": metadata(["ompi_info", "--version"]) if Path("/usr/bin/ompi_info").exists() else metadata(mpi + ["--version"]),
        "cuda": metadata(shlex.split(os.environ.get("NVCC", "nvcc")) + ["--version"]),
        "cpu_flags": os.environ.get("CXXFLAGS", "-O3 -std=c++17 -Wall -Wextra"),
        "gpu_flags": os.environ.get("CUDAFLAGS", "-O3 -std=c++17 -lineinfo"),
    }
    (args.out / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")

    @lru_cache(maxsize=None)
    def expected(rows, cols):
        return result(subprocess.check_output(["bin/seq", str(rows), str(cols), "6"], text=True))

    fields = ["suite", "version", "n", "m", "ranks", "threads", "size", "trial",
              "seconds", "best", "i", "j", "checksum", "peak_rank_rss_kib", "device_buffers_bytes"]
    with (args.out / "runs.csv").open("w", newline="") as output, (args.out / "commands.log").open("w") as log:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()

        def run(suite, version, rows=n, cols=m, ranks=1, threads=1, size=64):
            prefix = mpi + ["-np", str(ranks)] if version in ("mpi", "hybrid") else []
            command = prefix + [sys.executable, "memory.py", f"bin/{version}",
                                str(rows), str(cols), "6", str(size)]
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
            # GPU allocations in gpu.cu: two sequences, rolling edges,
            # Result slots and the final result. Result has CUDA ABI size 24.
            gpu_bytes = ""
            if version.startswith("cuda"):
                nr, nc = (rows+size-1)//size, (cols+size-1)//size
                edge_count = 3*(cols+1) if version == "cuda_naive" else cols+1+rows+1+nr
                slots = cols if version == "cuda_naive" else nc
                gpu_bytes = rows+cols+2+edge_count*4+(slots+1)*24
            for trial in range(1, 6):
                log.write(f"OMP_NUM_THREADS={threads} {shlex.join(command)}\n")
                log.flush()
                run_output = subprocess.run(command, text=True, capture_output=True, env=env)
                log.write(run_output.stdout + run_output.stderr + "\n")
                log.flush()
                run_output.check_returncode()
                observed = result(run_output.stdout)
                if observed != expected(rows, cols):
                    raise RuntimeError(f"{version}: result {observed} disagrees with sequential")
                memory = re.findall(r"PEAK_RSS_KIB=(\d+)", run_output.stderr)
                writer.writerow(dict(zip(fields, [suite, version, rows, cols, ranks, threads, size, trial,
                    float(run_output.stdout.split("time=")[1]), *observed, max(map(int, memory)), gpu_bytes])))
                output.flush()
            print(suite, version, rows, cols, ranks, threads, size, flush=True)

        if args.mode == "check-model":
            # Re-test the integer optimum from the laptop fit.
            run("mpi_model", "mpi", ranks=min(args.cores, 4, m), size=10)
            return
        if args.mode != "gpu":
            run("baseline", "seq")
            for tile in [16, 32, 64, 128, 256]:
                run("omp_tune", "omp_tile", threads=args.cores, size=tile)
            output.flush()
            with (args.out / "runs.csv").open() as measured:
                tuning = list(csv.DictReader(measured))
            from statistics import median
            tile = min([16, 32, 64, 128, 256], key=lambda size: median(
                float(row["seconds"]) for row in tuning if row["suite"] == "omp_tune" and int(row["size"]) == size))
            for threads in levels:
                run("omp_scale", "omp_diag", threads=threads)
                run("omp_scale", "omp_tile", threads=threads, size=tile)

        if args.mode in ("cpu", "all"):
            with (args.out / "pingpong.csv").open("w") as ping:
                cmd = mpi + ["-np", "2", "bin/pingpong"]
                log.write(shlex.join(cmd) + "\n")
                subprocess.run(cmd, stdout=ping, stderr=log, check=True)
            ranks = min(args.cores, 4, m)
            for height in [16, 64, 128, 256, 512, 1024, 4096]:
                run("mpi_model", "mpi", ranks=ranks, size=height)
            for ranks in levels:
                run("mpi_strong", "mpi", ranks=ranks, size=128)
                run("mpi_weak", "mpi", cols=max(1, m // args.cores) * ranks, ranks=ranks, size=128)
            run("hybrid_compare", "mpi", ranks=args.cores, size=128)
            run("hybrid_compare", "hybrid", ranks=1, threads=args.cores, size=n)  # One rank needs no pipeline cuts.

        if gpu:
            run("gpu_compare", "cuda_naive", size=32)
            for size in [16, 32, 48, 64, 96]:
                run("gpu_tune", "cuda_tile", size=size)
                run("gpu_tune", "cuda_opt", size=size)

if __name__ == "__main__":
    main()
