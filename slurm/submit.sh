#!/bin/bash
# Submit a sweep made by `python -m experiments.sweep make <spec>`, from the repo root:
#     bash slurm/submit.sh $REDISTRICTING_SWEEPS/<name>     (after: source slurm/cluster.env)
# Settings (environment variables, defaults in brackets):
#   PARTITION [mit_normal]   TIME [04:00:00] per run task   MEM [4G] per run task
#   PREP_TIME [01:00:00]     PREP_MEM [8G] per prep task (CA needs > 4G)
#   PER_TASK [1] runs per array index   MAXRUN [96] running at once
#   REQUEUE [1 on mit_preemptable, else 0]  put a preempted task back in the queue (it restarts
#                            that run; finished runs are skipped through done/)
#   ARRAY [all]              only these array indices, e.g. "$(.conda/bin/python -m experiments.sweep
#                            todo <dir> --exclude 16,17)" to move what is left to another partition
#   SKIP_PREP [0]            1 = no prep array (state data and pools already built by an earlier submit)
# Prep (state data + pools) runs first as its own array; the run array starts when
# prep has finished (afterany: a failed prep shows up in logs/ and failed/, and the
# runs for that state then build what they need themselves).
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env
D=${1:?usage: slurm/submit.sh <sweep dir>}
PARTITION=${PARTITION:-mit_normal}; TIME=${TIME:-04:00:00}; MEM=${MEM:-4G}
PREP_TIME=${PREP_TIME:-01:00:00}; PREP_MEM=${PREP_MEM:-8G}; PER_TASK=${PER_TASK:-1}; MAXRUN=${MAXRUN:-96}
if [ "$PARTITION" = "mit_preemptable" ]; then REQUEUE=${REQUEUE:-1}; else REQUEUE=${REQUEUE:-0}; fi
SKIP_PREP=${SKIP_PREP:-0}
RQ=(); [ "$REQUEUE" = "1" ] && RQ=(--requeue)
read -r N P < <(.conda/bin/python -m experiments.sweep count "$D")
M=$(( (N + PER_TASK - 1) / PER_TASK ))
ARRAY=${ARRAY:-0-$((M - 1))}
if [ -z "$ARRAY" ]; then echo "nothing to submit"; exit 0; fi
mkdir -p "$D/logs"
DEP=()
if [ "$SKIP_PREP" != "1" ]; then
  prep=$(sbatch --parsable -p "$PARTITION" -t "$PREP_TIME" --mem="$PREP_MEM" ${RQ[@]+"${RQ[@]}"} --array=0-$((P - 1)) \
         -o "$D/logs/prep_%A_%a.out" --export=ALL,SWEEP="$D" slurm/prep.sbatch)
  DEP=(--dependency=afterany:"$prep")
  echo "prep array $prep ($P tasks)"
fi
run=$(sbatch --parsable -p "$PARTITION" -t "$TIME" --mem="$MEM" ${DEP[@]+"${DEP[@]}"} ${RQ[@]+"${RQ[@]}"} \
      --array="$ARRAY"%"$MAXRUN" -o "$D/logs/run_%A_%a.out" \
      --export=ALL,SWEEP="$D",PER_TASK="$PER_TASK" slurm/run.sbatch)
echo "run array $run (indices $ARRAY, $N runs in the sweep, $PER_TASK per index) on $PARTITION$([ "$REQUEUE" = "1" ] && echo ', requeue on preemption')"
echo "watch:  squeue -u \$USER      progress:  .conda/bin/python -m experiments.sweep status $D"
