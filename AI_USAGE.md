Adam Demiroski | CE-403 | Personal ID 6

I used ChatGPT Codex to help interpret the assignment, organize the repository and generate the initial C++ and CUDA implementations. Its assistance included the sequential and OpenMP versions, MPI and hybrid pipeline, GPU reductions, test oracle, timing scripts, pipeline model, graphs and report text.

I also asked Codex to inspect the existing implementation, set up the tools in Ubuntu under WSL2, run tests and measurements on my laptop, investigate profiling and prepare the repository and PDF. I enabled NVIDIA performance counter access in the Windows control panel. Codex ran Nsight Compute five times, checked the result fields and added counter medians and an interpretation to the report. These were assistant-operated runs. The earlier hosted smoke tests were separate and were excluded from the laptop analysis.

One error was in the AI-generated benchmark script. It created an environment containing OMP_NUM_THREADS and wrote that number to the log, but the subprocess call did not pass the environment to the executable. The command log alone could therefore suggest that a thread sweep had happened even if every trial used the default team size. Codex caught this by comparing the environment setup with the actual subprocess call during review. It added env=env before running the laptop sweep and also excluded the sequential baseline from the tile-size selection.

Codex assisted with interpreting the measured data and drafting this disclosure. The results document automated checks, not a personal live demonstration. I remain responsible for reviewing the implementation, explaining its limits and making changes during the defense.
