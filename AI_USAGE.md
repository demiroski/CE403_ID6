Draft AI usage statement for Adam Demiroski. Verify and update this statement after your own runs and before submission.

ChatGPT Codex helped translate the assignment into a source layout and generated initial sequential, OpenMP, MPI and CUDA implementations, verification cases, benchmark scripts and report text. It assisted with interpreting the wavefront dependencies and deriving the MPI pipeline model.

The assistant initially attempted to build MPI using the workspace's mpicxx, assuming the wrapper indicated a usable SDK. The build failed because mpi.h was absent. The assistant identified the missing headers from the compiler output and used a temporary Open MPI ABI adapter solely for hosted smoke tests. The repository builds against the normal MPI SDK. The hosted smoke measurements identify their environment and should be replaced by my own run before submission.

Before handing in the project, I will record the tests and measurements I personally ran, update the tools and usage described here, and verify that I can explain and modify each code path during the defense.
