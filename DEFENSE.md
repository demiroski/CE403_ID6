# Live defense notes

## Start the demo

Run `bin/seq 10 10 0` to show the instructor's public case. Repeat with ID 6 and with an OpenMP executable. Show that the score, position and checksum agree even though the times differ. Open the main summary table and point to the corresponding rows in the raw log.

## Explain the design in simple English

- **Sequential.** “I compute the grid row by row. Each cell takes the maximum of zero, the diagonal with a match or mismatch score, the top plus gap and the left plus gap. After a row is complete, I reuse the older row buffer.”
- **OpenMP.** “The upper and left neighbors are on the previous anti-diagonal. The upper-left neighbor is two anti-diagonals back. Cells on the same anti-diagonal can run together. Tiling applies the same idea to larger blocks and cuts the number of global barriers.”
- **MPI.** “Each rank owns a strip of columns. It receives the left edge before computing a row block. It sends the right edge and the corner to the next rank. Several rank/block pairs can be ready at the same time.”
- **CUDA.** “The naive version launches once per cell anti-diagonal. The tiled version launches once per tile anti-diagonal. Each thread block computes a tile in shared memory. The optimized version uses warp shuffles for result reduction.”
- **Correctness.** “A larger score wins. For equal scores I choose the smaller one-based linear position, which means the earlier row and then the earlier column. The checksum is an unsigned 32-bit sum.”
- **Model.** “A stage has a compute part and a communication part. Small blocks pay fixed message cost many times. Large blocks make ranks wait longer when filling and draining the pipeline. I fit the message cost from ping-pong and compare the predicted minimum with measured timings.”
- **Hybrid.** “One MPI rank puts the tile loop on several OpenMP threads. I compare it with the same number of cores running pure MPI and explain the measured difference.”

## Practice the live change

1. Change the OpenMP tile from 32 to 64 as an argument. Predict how tile count, barriers and concurrent work change. Confirm the result fields still match.
2. Change the MPI block height from 64 to 512. Predict the reduction in messages and explain why runtime might rise. Show the data in the model plot.
3. Trace the top-left corner of a tile. Point to the extra entry in the incoming right-edge segment and show which cell produced it.
4. Explain how to select the last tied position instead. Change the comparison in both Result methods and change the MPI position reduction to MAX with sentinel zero. Update the oracle before checking results.
5. Run a rectangular case with a short final tile. Explain why clipping tile dimensions preserves the score.
6. Open page 7 and logs/gpu/profile/ncu.csv. Explain why all 128 threads must reach the barrier even when only 48 can update cells. The median barrier stall was 8.48 warp cycles per issued instruction. DRAM throughput reached 2.68% of peak in the sampled waves. Shared-memory conflicts and device DRAM traffic are separate measurements. A shuffle reduction leaves the barriers inside the tile loop unchanged.
