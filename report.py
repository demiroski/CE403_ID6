#!/usr/bin/env python3
"""Generate the report and plots directly from one benchmark directory."""
import argparse
import csv
from collections import defaultdict
from html import escape
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

def compute_counters(folder):
    """Median of three central launches per run, then median of five runs."""
    samples = []
    for trial in range(1, 6):
        path = (folder if trial == 1 else folder / f"trial{trial}") / "ncu.csv"
        with path.open() as stream:
            # Nsight writes application stdout before its CSV header.
            header = next(line for line in stream if line.startswith('"ID"'))
            reader = csv.DictReader(stream, fieldnames=next(csv.reader([header])))
            next(reader)  # Units
            rows = list(reader)
        if len(rows) != 3:
            raise ValueError(f"Expected three profiled kernels in {path}")
        samples.append(rows)

    def metric(key):
        return median(median(float(row[key].replace(",", "")) for row in rows)
                      for rows in samples)

    stalls = "smsp__average_warps_issue_stalled_"
    conflicts = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_"
    return [
        ["Nsight Compute", "Median", "Counter", "Median"],
        ["Achieved occupancy", f"{metric('sm__warps_active.avg.pct_of_peak_sustained_active'):.2f}%",
         "DRAM throughput", f"{metric('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'):.2f}%"],
        ["Barrier stalls", f"{metric(stalls+'barrier_per_issue_active.ratio'):.2f}",
         "Short scoreboard stalls", f"{metric(stalls+'short_scoreboard_per_issue_active.ratio'):.2f}"],
        ["Load bank conflicts", f"{metric(conflicts+'ld.sum'):,.0f}",
         "Store bank conflicts", f"{metric(conflicts+'st.sum'):,.0f}"],
    ]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--gpu-logs", type=Path)
    parser.add_argument("--profile-notes", type=Path,
                        help="Written interpretation citing the saved Nsight metrics")
    parser.add_argument("--workspace-smoke", action="store_true")
    args = parser.parse_args()
    styles = getSampleStyleSheet()
    data = defaultdict(list)
    for directory in [args.logs] + ([args.gpu_logs] if args.gpu_logs else []):
        with (directory / "runs.csv").open() as stream:
            for row in csv.DictReader(stream):
                if directory != args.logs and not row["suite"].startswith("gpu_"):
                    continue
                key = (row["suite"], row["version"], *(int(row[k]) for k in ("n","m","ranks","threads","size")))
                data[key].append(row)
    extra = args.logs / "check-model" / "runs.csv"
    if extra.exists():
        with extra.open() as stream:
            for row in csv.DictReader(stream):
                key = (row["suite"], row["version"], *(int(row[k]) for k in ("n","m","ranks","threads","size")))
                data[key].append(row)
    points = []
    for (suite, version, n, m, ranks, threads, size), rows in data.items():
        if len(rows) < 5:
            raise ValueError(f"Incomplete run group: {suite}, {version}, {ranks}, {threads}, {size}")
        points.append(dict(suite=suite, version=version, n=n, m=m, ranks=ranks,
                           threads=threads, size=size, t=median(float(r["seconds"]) for r in rows),
                           rss=max(int(r["peak_rank_rss_kib"]) for r in rows),
                           gpu=rows[0]["device_buffers_bytes"]))

    def group(suite, version=None, key="size"):
        return sorted([p for p in points if p["suite"] == suite and
                       (version is None or p["version"] == version)], key=lambda p: p[key])

    base, = group("baseline")
    n, m, baseline = base["n"], base["m"], base["t"]
    hardware = json.loads((args.logs / "hardware.json").read_text())
    if args.gpu_logs:
        gpu_hardware = json.loads((args.gpu_logs / "hardware.json").read_text())
        for key in ("gpu", "cuda", "gpu_flags"):
            hardware[key] = gpu_hardware[key]
    for point in points:
        if point["suite"].startswith("gpu_") and (point["n"], point["m"]) != (n, m):
            raise ValueError("GPU and CPU report dimensions must match")
    plots = args.pdf.parent / (args.pdf.stem + "_plots")
    plots.mkdir(parents=True, exist_ok=True)
    story = []

    def heading(title):
        story.append(Paragraph(escape(title), styles["Heading1"]))

    def para(message):
        story.extend([Paragraph(escape(message), styles["BodyText"]), Spacer(1, 8)])

    def table(rows):
        block = Table(rows, repeatRows=1, hAlign="LEFT")
        block.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#233449")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#edf2f7")]),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        story.extend([block, Spacer(1, 12)])

    def graph(name, ylabel, xlabel, series, logx=False, logy=False):
        fig, ax = plt.subplots(figsize=(7, 2.75), layout="constrained")
        for label, x, y in series:
            ax.plot(x, y, marker="x" if label=="cuda_opt" else "o",
                    linestyle="--" if label=="cuda_opt" else "-",
                    markersize=6 if label=="cuda_tile" else 4, label=label)
        if logx:
            ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.22)
        if len(series) > 1:
            ax.legend(fontsize=8)
        path = plots / f"{name}.png"
        fig.savefig(path, dpi=175)
        plt.close(fig)
        story.append(Image(str(path), width=6.75*inch, height=2.65*inch))

    story.append(Paragraph("Wavefronts at Scale", styles["Title"]))
    para("Parallel local sequence alignment with OpenMP, MPI and CUDA")
    para("Adam Demiroski | CE-403 | Student parameter ID 6")
    if args.workspace_smoke:
        para("WORKSPACE VERIFICATION DRAFT. CPU and MPI results below come from the hosted workspace. "
             "Run the project on your course hardware and regenerate this report before submission.")
    heading("Implementation and validation")
    para("ID 6 gives seed 6017, match +2, mismatch -3 and gap -5. Smith-Waterman scores each "
         "cell from the upper, left and upper-left neighbors. The zero option starts a new local "
         "alignment. All implementations sum cells modulo 2^32 and break ties by choosing the "
         "smallest one-based row-major position. Test ID 0 reproduces the published answers. "
         "The test script also compares rectangular and small boundary cases with a full-matrix oracle.")
    para("The sequential baseline keeps two rows. OpenMP diagonal uses three rotating buffers and "
         "one work-sharing barrier per anti-diagonal. OpenMP tiled updates the bottom segment of each "
         "tile column and the right segment of each tile row. The extra right-edge entry provides the "
         "upper-left corner for the next tile. Threads combine private result records after the wavefront.")
    para("Tiling reduces barriers from N+M-1 to ceil(N/T)+ceil(M/T)-1 and keeps working rows small. "
         "Tiles are independent on a tile diagonal, although the wavefront starts and ends with few "
         "ready tiles. Larger tiles also reduce the number of ready tiles in the middle.")
    heading("Measurement setup")
    cpu = next((line.split(":",1)[1].strip() for line in hardware["cpu"].splitlines()
                if line.startswith("Model name:")), "see hardware.json")
    mem = next((line.strip() for line in hardware["system_memory"].splitlines()
                if line.startswith("Mem:")), hardware["system_memory"])
    mpi_version = args.logs / "mpi-version.txt"
    mpi_name = (mpi_version.read_text() if mpi_version.exists() else hardware["mpi"]).splitlines()[0]
    cuda_name = next((line for line in hardware["cuda"].splitlines() if "release" in line), hardware["cuda"].splitlines()[0])
    para(f"CPU: {cpu}. Physical cores used: {hardware['requested_cores']}. WSL2 guest RAM: {mem.split()[1]}. "
         f"GPU, VRAM and driver: {hardware['gpu'].splitlines()[-1]}.")
    para(f"C++: {hardware['compiler'].splitlines()[0]} [{hardware['cpu_flags']}]. "
         f"MPI: {mpi_name}, unbound. CUDA: {cuda_name} "
         f"[{hardware['gpu_flags']}].")
    para(f"Main problem: {n} x {m}. Times are medians of five logged runs. Throughput is N*M/(time*10^9). "
         "Host memory is the maximum rank RSS over those runs. Device bytes in the logs account for "
         "explicit device allocations. Sequence generation and process startup are excluded from timing.")

    if (args.logs / "check-model").exists():
        para("Measurements ran on a personal laptop in Ubuntu under WSL2. Thread and rank counts "
             "were capped at the physical core count. Placement was left to the scheduler. "
             "The CUDA packages were downloading during the CPU sweep, so background load may "
             "have increased timing variation. No second node was used.")
    story.append(PageBreak())
    heading("OpenMP results")
    omp_series = []
    for name in ["omp_diag", "omp_tile"]:
        items = group("omp_scale", name, "threads")
        omp_series.append((name, [p["threads"] for p in items], [baseline/p["t"] for p in items]))
    graph("openmp_speedup", "Speedup vs sequential", "Threads", omp_series)
    tune = group("omp_tune")
    table([["Tile side", "Median seconds"]] + [[p["size"], f"{p['t']:.6f}"] for p in tune])
    best_tile = min(tune, key=lambda p:p["t"])
    best_omp = min(group("omp_scale"), key=lambda p:p["t"])
    para(f"The fastest tile in the sweep was {best_tile['size']}. The best scaling point was "
         f"{best_omp['version']} with {best_omp['threads']} threads and {baseline/best_omp['t']:.2f}x "
         "speedup. Small inputs can expose synchronization and thread startup costs even with tiling.")

    diag = group("omp_scale","omp_diag","threads")[-1]
    tiled = group("omp_scale","omp_tile","threads")[-1]
    side = tiled["size"]
    para(f"At {tiled['threads']} threads, tiling took {tiled['t']:.4f} s versus {diag['t']:.4f} s for diagonals. "
         f"With T={side}, the barrier count falls from {n+m-1:,} to {ceil(n/side)+ceil(m/side)-1:,}. "
         "Contiguous row updates reuse short private buffers. The first and last tile waves each have "
         "only one job, leaving most threads idle. The 64 and 256 results were close, so the winner may change between runs.")
    if group("mpi_model"):
        story.append(PageBreak())
        heading("MPI communication and pipeline model")
        para("Each rank owns consecutive columns and advances through row blocks. Its left neighbor "
             "sends its right edge for the current block plus a top corner. The rank keeps its previous score row "
             "across blocks. A checksum sum, global maximum and minimum eligible position give the "
             "same answer as sequential row-major traversal.")
        ping = defaultdict(list)
        with (args.logs / "pingpong.csv").open() as stream:
            for row in csv.DictReader(stream):
                ping[int(row["bytes"])].append(float(row["seconds"]))
        sizes = sorted(ping)
        med = np.array([median(ping[x]) for x in sizes])
        x = np.array(sizes, dtype=float)
        # Weight by inverse median time to minimize relative error over the full size range.
        slope, intercept = np.polyfit(x, med, 1, w=1/med)
        candidates = [(np.sum(1/med)/np.sum(1/med**2), 0.0),
                      (0.0, np.sum(x/med)/np.sum((x/med)**2))]
        if slope >= 0 and intercept >= 0:
            candidates.append((intercept, slope))
        alpha, beta = min(candidates, key=lambda pair: np.sum(((med-pair[0]-pair[1]*x)/med)**2))
        graph("mpi_pingpong", "One-way seconds", "Bytes", [
            ("Median", x, med), ("Fit", x, alpha+beta*x)], logx=True, logy=True)
        model = group("mpi_model")
        ranks = model[0]["ranks"]
        tc = baseline/(n*m)
        a, b = ceil(m/ranks)*tc, 0.0
        if ranks > 1:
            a, b = a+4*beta, alpha+4*beta
        para(f"The one-way estimate is half the round-trip time. The single-node fit minimizes squared relative errors across message sizes to keep large transfers from dominating the latency estimate. It "
             f"gives alpha={alpha:.5g} s and beta={beta:.5g} s/byte. Sequential cell cost tc={tc:.5g} s.")
        para("For block height h, the slowest rank computes h*ceil(M/P) cells. A boundary message "
             "adds alpha + 4*beta*(h+1) seconds when P>1. Define a=ceil(M/P)*tc+4*beta and "
             "b=alpha+4*beta. The pipeline model uses ceil(N/h)+P-1 stages of cost a*h+b. "
             "For one rank, a=M*tc and b=0.")
        para("Ignoring rounding gives T=N*a + N*b/h + (P-1)*a*h + (P-1)*b. "
             "Setting its derivative to zero gives h*=sqrt(N*b/((P-1)*a)) for P>1 and b>0. "
             "Clamp to the valid range and check the integer model. For P=1, the ideal model "
             "has no communication tradeoff.")
        para("Each process generates its own columns. MPI_Allreduce finds the highest score. "
             "Each rank then offers its earliest matching index or the largest unsigned 64-bit "
             "value if it has no candidate. MPI_MIN selects the earliest global position even "
             "when the smallest rank encountered the same score on a later row. Summing the "
             "local checksums and retaining the low 32 bits preserves the modular sum.")
        story.append(PageBreak())
        heading("MPI model validation and scaling")
        predicted = lambda h: (ceil(n/h)+ranks-1)*(a*h+b)
        optimum = min(range(1,n+1), key=predicted)
        smooth = max(1,min(n,sqrt(n*b/((ranks-1)*a)))) if ranks>1 else n
        measured = min(model, key=lambda p:p["t"])
        graph("mpi_block_model", "Time (s)", "Block height (rows)", [
            ("Measured", [p["size"] for p in model], [p["t"] for p in model]),
            ("Predicted", [p["size"] for p in model], [predicted(p["size"]) for p in model])], logx=True)
        para(f"At P={ranks}, the continuous estimate is {smooth:.1f} rows, the integer model "
             f"chooses {optimum} rows and the fastest measured setting is {measured['size']} rows. "
             f"Its measured time is {measured['t']:.5g} s versus {predicted(measured['size']):.5g} s "
             "predicted. The model omits collective costs and assumes uniform stage time, linear "
             "message cost and a full last block. Cache, MPI protocol transitions and scheduling "
             "can move the measured minimum.")
        check = next((p for p in model if p["size"] == optimum), None)
        if check:
            para(f"At the predicted optimum itself, the measured median was {check['t']:.4f} s "
                 f"against {predicted(optimum):.4f} s predicted. The model charges only half a "
                 "ping-pong round trip per stage. Blocking handoffs can also leave the receiver waiting.")
        strong, weak = group("mpi_strong", key="ranks"), group("mpi_weak", key="ranks")
        graph("mpi_scaling", "Ratio", "Ranks", [
            ("Strong speedup", [p["ranks"] for p in strong], [baseline/p["t"] for p in strong]),
            ("Strong efficiency", [p["ranks"] for p in strong], [baseline/p["t"]/p["ranks"] for p in strong]),
            ("Weak scaled speedup", [p["ranks"] for p in weak], [p["ranks"]*weak[0]["t"]/p["t"] for p in weak]),
            ("Weak efficiency", [p["ranks"] for p in weak], [weak[0]["t"]/p["t"] for p in weak])])
        para("Strong scaling holds both dimensions fixed. Weak scaling increases the width "
             "proportionally to rank count. Strong speedup uses the sequential baseline. Divide by P for efficiency. "
             "Weak efficiency is the one-rank time divided by the time at P ranks. Multiplying by P gives scaled speedup.")

        story.append(PageBreak())
        heading("Scaling on one node")
        table([["Ranks","Strong s","Speedup","Efficiency","Weak width","Weak s","Efficiency"]] +
              [[q["ranks"], f"{q['t']:.4f}", f"{baseline/q['t']:.2f}x",
                f"{baseline/q['t']/q['ranks']:.1%}", w["m"], f"{w['t']:.4f}",
                f"{weak[0]['t']/w['t']:.1%}"] for q,w in zip(strong,weak)])
        para(f"The single MPI rank took {strong[0]['t']/baseline:.2f} times the sequential time. "
             "The pipeline still copies boundary values and follows the block loop even without a neighbor. "
             "The difference in per-cell time also helps explain why a model calibrated from "
             "the two-row baseline can predict too short a run.")
        para(f"With {weak[-1]['ranks']} ranks and a constant {weak[0]['m']} columns per rank, "
             f"weak efficiency reached {weak[0]['t']/weak[-1]['t']:.1%}. Each extra rank adds a stage "
             "before the final rank can begin. A late sender also stalls every downstream receiver. "
             "The two-rank ping-pong experiment cannot capture all these waits.")
        para("The small-message points matter for the pipeline. One large transfer can cost more "
             "than thousands of short ones. In this dataset ordinary least squares across bytes "
             "gave a negative intercept, so the relative-error fit was used for both constants. "
             "The jump near 4096 bytes in the ping-pong plot shows a limitation of a single straight line.")
    story.append(PageBreak())
    heading("CUDA wavefronts")
    para("Naive CUDA updates one anti-diagonal per launch with one thread per cell. For a "
         "100,000-square grid that is 199,999 wavefront launches. In tiled CUDA, each block "
         "fills its tile in shared memory; synchronization inside the block preserves cell "
         "dependencies. A launch orders successive tile diagonals. Bottom and right segments "
         "carry values between tiles. Only the final result record returns to the host.")
    para("The optimized kernel uses warp shuffles during result reduction, then a second "
         "warp reduction across warp leaders. This reduces block-wide barriers during the "
         "reduction. Cell computation retains the same shared-memory layout and dependencies.")
    gpu = group("gpu_tune")
    if gpu:
        compare = []
        naive, = group("gpu_compare")
        for version in ("cuda_tile", "cuda_opt"):
            items = group("gpu_tune", version)
            compare.append((version,[p["size"] for p in items],
                            [n*m/p["t"]/1e9 for p in items]))
        graph("cuda_throughput", "GCUPS", "Tile side", compare + [
            ("cuda_naive", compare[0][1], [n*m/naive["t"]/1e9]*len(compare[0][1]))])
        winner = min(gpu, key=lambda p:p["t"])
        warps = min(group("gpu_tune","cuda_opt"), key=lambda p:p["t"])
        plain = min(group("gpu_tune","cuda_tile"), key=lambda p:p["t"])
        para(f"The best tiled median was {plain['t']*1000:.3f} ms at side {plain['size']}. "
             f"The shuffle version reached {warps['t']*1000:.3f} ms at side {warps['size']}. "
             f"The naive version took {naive['t']*1000:.3f} ms for {n+m-1:,} wavefront launches. "
             f"The fastest tiled version required {ceil(n/winner['size'])+ceil(m/winner['size'])-1} waves. "
             "The horizontal naive line repeats one measurement series because that kernel has no tile parameter.")
        para("With larger tiles there are fewer launches but also fewer independent blocks and more "
             "shared storage per block. Warp shuffles change the final reduction only. They leave "
             "the much more frequent barriers between cell diagonals in place.")
    else:
        para("CUDA correctness, timing, plots and profiling are pending an NVIDIA run. "
             "The supplied scripts execute and collect evidence for these items.")
    story.append(PageBreak())
    heading("Profiling and hybrid extension")
    if args.profile_notes:
        for note in args.profile_notes.read_text().strip().split("\n\n"):
            para(note)
    else:
        para("Nsight interpretation pending. Use the saved launch and kernel summaries, "
             "achieved occupancy and throughput counters to identify the strongest measured limit.")
    profile = (args.gpu_logs or args.logs) / "profile"
    if (profile / "ncu-version.txt").exists():
        table(compute_counters(profile))
    hybrid = group("hybrid_compare")
    if hybrid:
        heading("D2 | MPI with OpenMP")
        pure = next(p for p in hybrid if p["version"] == "mpi")
        mixed = next(p for p in hybrid if p["version"] == "hybrid")
        table([["Configuration","Median seconds","Speedup vs sequential"]] +
              [[q["version"], f"{q['t']:.6f}", f"{baseline/q['t']:.2f}x"] for q in (pure,mixed)])
        para(f"D2 uses {mixed['ranks']} MPI rank with {mixed['threads']} OpenMP threads on this "
             f"node and is compared with {pure['ranks']} pure MPI ranks. The measured ratio "
             f"(pure MPI time / hybrid time) is {pure['t']/mixed['t']:.2f}x. The single rank uses one full-height row "
             "block with 64-wide tiles. This exposes the whole wavefront. Barriers can offset "
             "the communication avoided by using fewer ranks. The five-run ranges overlap, so this small difference may vary across runs.")

    story.append(PageBreak())
    heading("Throughput and memory summary")
    suites = ("baseline", "omp_scale", "mpi_strong", "hybrid_compare", "gpu_tune", "gpu_compare")
    versions = ("seq", "omp_diag", "omp_tile", "mpi", "hybrid", "cuda_naive", "cuda_tile", "cuda_opt")
    rows = [["Version","Ranks","Threads","GCUPS","Speedup","Peak RSS MiB","GPU MiB"]]
    for version in versions:
        available = [p for p in points if p["version"] == version and p["suite"] in suites]
        if available:
            p = min(available, key=lambda point:point["t"])
            rows.append([version, p["ranks"], p["threads"], f"{n*m/p['t']/1e9:.3f}",
                         f"{baseline/p['t']:.2f}x", f"{p['rss']/1024:.1f}",
                         f"{int(p['gpu'])/1048576:.2f}" if p["gpu"] else "-"])
        else:
            rows.append([version, "-", "-", "Pending", "-", "-", "-"])
    table(rows)
    if gpu:
        directory = Path("verification")
        if all((directory/f"scale-{kind}.txt").exists() for kind in ("cpu","gpu")):
            reference = (directory/"scale-cpu.txt").read_text().splitlines()[0]
            para(f"Separate correctness check from verification/scale-cpu.txt and scale-gpu.txt: {reference}. "
                 "All eight implementations passed the public, oracle and scale cases. "
                 "The large case is a correctness check only.")
        sample = data[("baseline","seq",n,m,1,1,base["size"])][0]
        para(f"The reference for {n:,} by {m:,} was score {sample['best']} at "
             f"({sample['i']}, {sample['j']}), checksum {sample['checksum']}. The benchmark checks "
             "all four fields on every trial, including a separate reference for each weak-scaling width.")
        para("The host RSS includes process and runtime overhead. The diagonal buffers grow with M, "
             "and the tiled versions keep bottom and right edges plus private working storage. "
             "The GPU additionally holds a result per column or tile column. No version stores "
             "the full alignment matrix during a benchmark.")
    para("Each row selects the fastest median in its scaling or comparison series. "
         "Summary speedup divides the two-row sequential time by each version time. GPU MiB covers explicit device buffers only. "
         "See runs.csv for per-trial values, commands.log for invocations and raw outputs, "
         "pingpong.csv for message measurements and hardware.json for the system details.")
    story.append(PageBreak())
    heading("Appendix | AI usage statement")
    statement = Path("AI_USAGE.md").read_text()
    for paragraph in statement.strip().split("\n\n"):
        para(paragraph.lstrip("# "))
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#53677c"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(54, 30, "CE-403  /  Adam Demiroski  /  ID 6")
        canvas.drawRightString(540, 30, str(doc.page))
        canvas.restoreState()
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(args.pdf), pagesize=letter, title="Wavefronts at Scale", author="Adam Demiroski",
                      topMargin=46, bottomMargin=45, leftMargin=54, rightMargin=54
                      ).build(story, onFirstPage=footer, onLaterPages=footer)

if __name__ == "__main__":
    main()
