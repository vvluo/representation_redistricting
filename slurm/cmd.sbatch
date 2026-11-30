#!/bin/bash
# One line of $CMDS per array task (line = SLURM_ARRAY_TASK_ID + 1), run from the repo root:
#     sbatch -p mit_normal -t 06:00:00 --mem=8G --array=0-11 -o <dir>/cmd_%A_%a.out \
#            --export=ALL,CMDS=<file> slurm/cmd.sbatch
#SBATCH -J rr-cmd
#SBATCH -c 1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/cluster.env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CMDS")
echo "task $SLURM_ARRAY_TASK_ID: $line"
eval ".conda/bin/python -W ignore $line"
