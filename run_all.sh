#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j all
python3 verify.py --cuda --large
python3 benchmark.py "$@"
