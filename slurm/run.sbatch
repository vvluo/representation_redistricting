#!/bin/bash
# Array body: PER_TASK consecutive training runs of the sweep (done ones are skipped).
# Submitted by slurm/submit.sh with SWEEP=<sweep dir> and PER_TASK exported.
#SBATCH -J rr-run
#SBATCH -c 1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/cluster.env
.conda/bin/python -m experiments.sweep run "$SWEEP" --per-task "${PER_TASK:-1}"
