#!/bin/bash
# One OVO-Bench worker: real-time tasks, then forward tasks, for one annotation file and one sensing setting on one
# GPU. Resumable: a finished group is skipped and an interrupted one continues from its last saved episode.
# usage: bash worker.sh <run name> <tag> <annotation.json> <gpu index> <learned|always_hi|rate_hi|rate_lo>
# Needs MODEL_DIR, STREAMODA_WEIGHTS and NODE_TMP in the environment (run.sh sets them).
set -u
name=$1; tag=$2; anno=$3; gpu=$4; policy=$5
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/../../env.sh"
X=$STREAMODA_WORK/ovo_bench
export PYTHONPATH=$PYTHONPATH:$here
export STREAMODA_MODEL_DIR=${MODEL_DIR:?} STREAMODA_WEIGHTS=${STREAMODA_WEIGHTS:?}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR=${NODE_TMP:?}/tmp STREAMO_AVI_REPAIR_LOG_DIR=$X/avi_logs
mkdir -p "$X/logs" "$NODE_TMP/tmp" "$NODE_TMP/frames"
cd "$here" || exit 5
for group in realtime forward; do
  run=${name}_${tag}_${policy}_${group}
  if [[ -e $X/output/$run/EVALUATION_COMPLETE.json ]]; then echo "$(date -u +%FT%TZ) $run already complete"; continue; fi
  echo "$(date -u +%FT%TZ) START $run on GPU $gpu"
  "$STREAMODA_PYTHON" "$here/run_ovo.py" --root "$STREAMODA_OVO_ROOT" --annotation "$anno" --gpu "$gpu" --group "$group" --policy "$policy" \
      --name "$run" --checkpoint "$(dirname "$STREAMODA_WEIGHTS")" --frame-cache "$NODE_TMP/frames" >> "$X/logs/$run.log" 2>&1 \
    || { echo "$(date -u +%FT%TZ) FAILED $run (see $X/logs/$run.log)"; exit 1; }
  echo "$(date -u +%FT%TZ) DONE $run"
done
