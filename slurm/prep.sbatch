#!/bin/bash
# Array body: build state data (if missing) and starter-map pools for one prep task.
# Submitted by slurm/submit.sh with SWEEP=<sweep dir> exported.
#SBATCH -J rr-prep
#SBATCH -c 1
#SBATCH --mem=4G                 # submit.sh overrides with PREP_MEM
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/cluster.env
.conda/bin/python -m experiments.sweep prep "$SWEEP"
