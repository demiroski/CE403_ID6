"""Measure peak host RSS for each executable, including individual MPI ranks."""
import resource
import subprocess
import sys

process = subprocess.run(sys.argv[1:])
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print(f"PEAK_RSS_KIB={rss}", file=sys.stderr, flush=True)
sys.exit(process.returncode)
