#!/bin/bash
# Submit a sweep made by `python -m experiments.sweep make <spec>`, from the repo root:
#     bash slurm/submit.sh $REDISTRICTING_SWEEPS/<name>     (after: source slurm/cluster.env)
# Settings (environment variables, defaults in brackets):
#   PARTITION [mit_normal]   TIME [04:00:00] per run task   MEM [4G] per run task
#   PREP_TIME [01:00:00]     PREP_MEM [8G] per prep task (CA needs > 4G)
#   PER_TASK [1] runs per array index   MAXRUN [96] running at once
# Prep (state data + pools) runs first as its own array; the run array starts when
# prep has finished (afterany: a failed prep shows up in logs/ and failed/, and the
# runs for that state then build what they need themselves).
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env
D=${1:?usage: slurm/submit.sh <sweep dir>}
PARTITION=${PARTITION:-mit_normal}; TIME=${TIME:-04:00:00}; MEM=${MEM:-4G}
PREP_TIME=${PREP_TIME:-01:00:00}; PREP_MEM=${PREP_MEM:-8G}; PER_TASK=${PER_TASK:-1}; MAXRUN=${MAXRUN:-96}
read -r N P < <(.conda/bin/python -m experiments.sweep count "$D")
M=$(( (N + PER_TASK - 1) / PER_TASK ))
mkdir -p "$D/logs"
prep=$(sbatch --parsable -p "$PARTITION" -t "$PREP_TIME" --mem="$PREP_MEM" --array=0-$((P - 1)) \
       -o "$D/logs/prep_%A_%a.out" --export=ALL,SWEEP="$D" slurm/prep.sbatch)
run=$(sbatch --parsable -p "$PARTITION" -t "$TIME" --mem="$MEM" --dependency=afterany:"$prep" \
      --array=0-$((M - 1))%"$MAXRUN" -o "$D/logs/run_%A_%a.out" \
      --export=ALL,SWEEP="$D",PER_TASK="$PER_TASK" slurm/run.sbatch)
echo "prep array $prep ($P tasks), run array $run ($M tasks x $PER_TASK runs, $N runs) on $PARTITION"
echo "watch:  squeue -u \$USER      progress:  .conda/bin/python -m experiments.sweep status $D"
