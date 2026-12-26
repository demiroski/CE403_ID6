# Wavefronts at Scale

CE-403 term project for Adam Demiroski. The program defaults to personal ID **6**, giving seed **6017**, match **+2**, mismatch **-3** and gap **-5**.

## Build and verify

Use an Ubuntu/Linux course machine with GCC, Open MPI development headers, NVIDIA CUDA Toolkit and an NVIDIA GPU. On Ubuntu or WSL, the CPU packages are:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make -j cpu
python3 verify.py --large
```

Install CUDA on the NVIDIA machine according to your course setup. Use the lab for MPI and NVIDIA profiling when available. Check the setup with `nvcc --version`, `nvidia-smi`, `nsys --version` and `ncu --version`.

```bash
make -j cuda
python3 verify.py --cuda --large
```

If MPI is unavailable, use `make omp` and `python3 verify.py --omp-only --large`. If your MPI launcher needs specific options, set `MPIEXEC` in the shell, for example `export MPIEXEC='mpirun --bind-to none'` for a smoke test. For performance runs use the placement policy approved by the lab and record it. By default use one MPI rank per process and avoid oversubscribing CPU cores.

## Run each version

Every alignment executable accepts `N M [ID=6] [tile_or_block]`. Its only stdout line gives the score, one-based position, checksum and elapsed seconds. Use ID 0 for the public tests and ID 6 for final measurements.

```bash
bin/seq 10 10 0
bin/seq 10 10 6
OMP_NUM_THREADS=4 bin/omp_diag 2000 3000 6
OMP_NUM_THREADS=4 bin/omp_tile 2000 3000 6 64
mpirun -np 4 bin/mpi 2000 3000 6 128
mpirun -np 2 bin/pingpong
OMP_NUM_THREADS=4 mpirun -np 1 bin/hybrid 2000 3000 6 128
bin/cuda_naive 2000 3000 6
bin/cuda_tile 2000 3000 6 32
bin/cuda_opt 2000 3000 6 32
```

For ID 0 at 10 x 10, expect `best=4 i=3 j=5 checksum=53`. For ID 6 on the same size, expect `best=6 i=9 j=7 checksum=69`. Times vary each run.

## Run the project on your hardware

Choose the number of physical cores available to the experiment. The example uses four. Use an unused output directory so earlier runs remain available. The script checks each result against the sequential implementation and logs five timings per point. Start with the example dimensions, then increase them as your hardware and time permit. Run the largest assigned sizes separately if requested by the instructor.

```bash
./run_all.sh --out logs/final --cores 4 --n 6000 --m 6000
```

Use `python3 benchmark.py --mode cpu --out logs/cpu --cores 4` for a separate CPU-only dataset when CUDA is unavailable on the same machine. If you run the GPU on a separate machine, use `--mode gpu` with the same dimensions. Generate the report with `--gpu-logs logs/gpu` to compare GPU throughput using the CPU dataset's sequential baseline.

Read `logs/final/runs.csv` to find the fastest GPU variant and tile. Pass that executable and tile to the profiler. The example profiles the optimized variant with tile 32.

```bash
./profile_cuda.sh logs/final/profile 6000 6000 32 cuda_opt
```

Read the Nsight runtime and kernel summaries alongside the achieved throughput and occupancy counters. In `profile-notes.txt`, record the exact variant, tile, metrics, values and relevant log names. Explain which measured limit dominates. If an NVIDIA profiling tool is unavailable or denies counter access, record that limitation and use the course lab for the missing evidence.

```bash
python3 report.py logs/final CE403_Report.pdf --profile-notes profile-notes.txt
```

With two hosts, set the launcher to place one rank on each host, run `bin/pingpong` and save the between-node CSV separately. The report generator's pipeline model uses the ping-pong fit from its main dataset. This is an ideal stage model that omits fill and drain effects beyond stage count, short last-block detail, collective costs and differences among MPI protocols.

## Laptop submission for ID 6

The report uses logs/cpu, logs/cpu/check-model and logs/gpu. The CPU metadata capture preceded toolkit installation. Ubuntu's mpirun --version returned a help-file error. See logs/cpu/mpi-version.txt for ompi_info output. The toolkit is recorded in the GPU dataset. For a clean repeat on the RTX 4060 Laptop GPU, run these commands from the project directory in Ubuntu WSL2.

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
export CUDAFLAGS='-O3 -std=c++17 -lineinfo -arch=sm_89'
export MPIEXEC='mpirun --bind-to none'
make -j3 all
make measure-cpu OUT=logs/repeat
make measure-gpu OUT=logs/repeat
```

Use a new OUT directory on each repeat. The targets include public tests, randomized small cases and a separate ID 6 correctness comparison at 100000 by 100000. The latter checks results only. Timing sweeps use 20000 by 20000 except for weak scaling. Each point gets five trials. The hybrid comparison uses a single full-height block to expose the whole tile wavefront on one rank. Pure MPI uses height 128. The extra four-rank check uses height 10 from the original fitted model. See verification/ for test summaries.

### Reproduce the submitted PDF and profile

Regenerate the PDF and its five figures from the committed logs in the project root.

```bash
python3 report.py logs/cpu CE403_Report.pdf --gpu-logs logs/gpu --profile-notes profile-notes.txt
```

The laptop used Ubuntu 26.04 with Open MPI 5.0.10, GCC 15.2, CUDA 12.4, Nsight Systems 2026.1.3 and Nsight Compute 2026.2.1 for the final counters. The Ubuntu 2023 Systems package returned API events only on this system. For the recorded kernel traces, the NVIDIA WSL package was extracted under the WSL user's local opt directory. With that CLI on PATH, repeat the profile separately from benchmarks.

```bash
export PATH="$HOME/.local/opt/ce403-ncu/opt/nvidia/nsight-compute/2026.2.1:$HOME/.local/opt/ce403-nsys/opt/nvidia/nsight-systems/2026.1.3/bin:$PATH"
bash profile_cuda.sh logs/repeat/profile 20000 20000 48 cuda_tile
```

The script records five Systems traces and five Compute runs. After enabling access to GPU performance counters, the Compute step was repeated separately with the newer CLI. To repeat only this step, use the following command with a fresh output directory.

```bash
NCU_ONLY=1 bash profile_cuda.sh logs/repeat/compute 20000 20000 48 cuda_tile
```

In logs/gpu/profile, tools.txt reflects the original Systems session and ncu-version.txt records the successful counter session. The first run is in that directory and trial2 through trial5 contain the other four. Each ncu.csv includes program output, a header, a units row and three kernel records after skipping 415 matching launches. The report takes each counter's median over those launches and then over the five runs. Profiler replay times are excluded from speedup calculations. See page 7 for the interpretation. Update profile-notes.txt when using different measurements.

The ZIP includes CE403_ID6.bundle. To restore the full Git history, run `git clone CE403_ID6.bundle ../CE403_restored` from the extracted directory. The bundle preserves executable permissions. If running directly from the ZIP extraction, invoke shell scripts with bash.

## Source map

| File | Responsibility |
|---|---|
| `common.hpp` | Official generator, score recurrence, ID settings and output format |
| `cpu.cpp` | Sequential two-row and OpenMP three-diagonal baselines |
| `tiles.hpp` | OpenMP tiled wavefront, also used inside the hybrid MPI rank |
| `mpi.cpp` | Column ownership, block pipeline and global reductions |
| `pingpong.cpp` | Two-rank latency and bandwidth experiment |
| `gpu.cu` | CUDA kernels and device-side reductions |
| `verify.py` | Public cases and independent small-matrix checks |
| `benchmark.py`, `report.py` | Reproducible measurements, plots and PDF |
