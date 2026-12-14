#!/bin/bash
# Runs the held-out panel on the given GPUs (one shard per GPU) and scores it. Never overwrites.
# usage: bash training/panel/eval_run.sh <2b|4b|9b> <label> <out dir> <gpu list, comma separated> [weights.safetensors]
# The panel file is built once with build_panel.py (STREAMODA_PANEL, default $STREAMODA_WORK/panel/panel.jsonl).
# Without a weights file the base model is evaluated.
set -u
size=$1; label=$2; out=$3; gpus=$4; weights=${5:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/../../env.sh"
streamoda_model "$size" || exit 2
panel=${STREAMODA_PANEL:-$STREAMODA_WORK/panel/panel.jsonl}
export TMPDIR=$STREAMODA_WORK/tmp STREAMO_AVI_REPAIR_LOG_DIR=$STREAMODA_WORK/panel/avi_logs
mkdir -p "$out" "$TMPDIR"
IFS=, read -ra G <<< "$gpus"; n=${#G[@]}
cd "$STREAMODA_TRAINER"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} "$STREAMODA_PYTHON" "$here/eval_panel.py" --model "$MODEL_DIR" ${weights:+--weights "$weights"} \
    --panel "$panel" --out "$out" --shard "$i/$n" --label "$label" > "$out/log.shard$i.txt" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
if [ $rc -ne 0 ]; then echo "EVAL FAILED $label" > "$out/FAILED"; exit 1; fi
python3 -I "$here/score_panel.py" "$out" "$label" > "$out/score.log" 2>&1 && touch "$out/DONE" || echo "SCORE FAILED" > "$out/FAILED"
