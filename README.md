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

For ID 0 at 10 × 10, expect `best=4 i=3 j=5 checksum=53`. For ID 6 on the same size, expect `best=6 i=9 j=7 checksum=69`. Times vary each run.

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

Update the AI usage appendix with your own observations. Review the plots and model against your measurements, commit your source and raw logs, share the repository with the instructor, and use the defense notes to prepare the demo. The dates in the distributed brief conflict, so check the active deadline in the course system or with the instructor.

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
| `verification/`, `logs/workspace-smoke/` | Preliminary hosted checks with environment metadata |

The included PDF is a workspace draft. The workspace had no CUDA toolkit or GPU, and its MPI wrapper lacked development headers. A temporary adapter linked the workspace MPI tests against its Open MPI runtime. The adapter is outside the submission. The supplied Makefile targets the normal SDK.
