#!/bin/bash
# Run one step on every pair json of a directory, one after another, on the local machine.
#
#   accuracy_optimized/run_all.sh <iaod|target_start|merge> <pairs dir> <runs dir>
#
# A pair whose results.json already exists is skipped, so the command can be rerun after an
# interruption.  Choose the GPU with CUDA_VISIBLE_DEVICES; to use several GPUs, split the pair
# files over several directories and start one run_all.sh per GPU.
set -uo pipefail
step=$1; pairs=$2; runs=$3
here=$(dirname "$0")
for pair in "$pairs"/*.json; do
  name=$(basename "$pair" .json)
  if [ -f "$runs/$name/results.json" ]; then echo "skip $name (done)"; continue; fi
  echo "[$(date +%H:%M:%S)] $step $name"
  "$here/run_pair.sh" "$step" "$pair" "$runs/$name" > /dev/null || echo "FAILED $name (see $runs/$name/run.log)"
done
