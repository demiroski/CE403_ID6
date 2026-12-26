#!/usr/bin/env python3
import argparse
import os
import random
import shlex
import subprocess

PUBLIC = {
    (10, 10): (4, 3, 5, 53),
    (1000, 1000): (22, 356, 813, 1026557),
    (2000, 3000): (24, 1994, 2135, 6187447),
    (20000, 20000): (32, 4969, 18131, 411094352),
}

def result(line):
    fields = line.strip().split()
    if [field.split("=")[0] for field in fields] != ["best", "i", "j", "checksum", "time"]:
        raise ValueError(f"Unexpected output: {line!r}")
    return tuple(int(field.split("=")[1]) for field in fields[:4])

def reference(n, m, student):
    """Small independent full-matrix oracle with unsigned recurrence checksum."""
    def base(stream, k):
        mask = (1 << 32) - 1
        x = (stream ^ (k * 0x9E3779B9)) & mask
        x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
        x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
        return (x ^ (x >> 16)) >> 30

    reading = student % 8
    gap = [-4, -5, -4, -5, -3, -6, -5, -6][reading]
    mismatch = [-3, -3, -2, -4, -4, -3, -3, -4][reading]
    match = 2 + student % 2
    seed = 1000 * student + 17
    a = [base(2 * seed, i) for i in range(n + 1)]
    b = [base(2 * seed + 1, j) for j in range(m + 1)]
    h = [[0] * (m + 1) for _ in range(n + 1)]
    best, ri, cj, checksum = -1, 1, 1, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score = match if a[i] == b[j] else mismatch
            value = max(0, h[i - 1][j - 1] + score, h[i - 1][j] + gap, h[i][j - 1] + gap)
            h[i][j] = value
            checksum += value
            if value > best:
                best, ri, cj = value, i, j
    return best, ri, cj, checksum % (1 << 32)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--omp-only", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--large", action="store_true", help="Run the largest public case on every backend")
    parser.add_argument("--scale-check", action="store_true", help="Also compare at 10 billion cells for ID 6")
    parser.add_argument("--gpu-only", action="store_true", help="Check only CUDA against the same references")
    args = parser.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="3", OMP_DYNAMIC="FALSE")
    launcher = shlex.split(env.get("MPIEXEC", "mpirun"))
    backends = [([], name) for name in ["seq", "omp_diag", "omp_tile"]]
    if not args.omp_only:
        backends += [(launcher + ["-np", "3"], name) for name in ["mpi", "hybrid"]]
    if args.gpu_only:
        backends = []
    if args.cuda or args.gpu_only:
        backends += [([], name) for name in ["cuda_naive", "cuda_tile", "cuda_opt"]]
    rng = random.Random(403)
    cases = [(n, m, 0, 17, expected) for (n, m), expected in PUBLIC.items()
             if args.large or (n, m) != (20000, 20000)]
    shapes = [(1, 1), (1, 17), (21, 1), (3, 2), (32, 33), (137, 139)]
    shapes += [(rng.randint(2, 30), rng.randint(2, 40)) for _ in range(8)]
    cases += [(n, m, student, 7 if n < 32 else 65, reference(n, m, student))
              for n, m in shapes for student in (0, 6)]
    if args.scale_check:
        expected = result(subprocess.check_output(["bin/seq","100000","100000","6"], text=True))
        print("100000 x 100000 ID 6 sequential reference (best, i, j, checksum)", expected)
        cases.append((100000, 100000, 6, 64, expected))
    for prefix, backend in backends:
        for n, m, student, tile, expected in cases:
            command = prefix + [f"bin/{backend}", str(n), str(m), str(student), str(tile)]
            run_env = env
            if args.scale_check and n == 100000:
                run_env = dict(env, OMP_NUM_THREADS="8")
                if backend == "hybrid":
                    command = launcher + ["-np", "1", "bin/hybrid", "100000", "100000", "6", "100000"]
            observed = result(subprocess.check_output(command, env=run_env, text=True))
            if observed != expected:
                raise SystemExit(f"{command}: expected {expected}; got {observed}")
        print(f"{backend}: {len(cases)} cases passed")

if __name__ == "__main__":
    main()
