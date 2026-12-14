#!/bin/bash
#SBATCH --job-name=streamoda-sb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# StreamingBench Real-Time Visual Understanding (2,500 questions) for one checkpoint on one GPU; 6 workers share it.
# usage: bash evaluation/streamingbench/run.sh <2b|4b|9b> <weights.safetensors> [lead seconds] [sb|ovo] [questions per task]
#        sbatch evaluation/streamingbench/run.sh ...          (submit from the repository root)
# lead: the question is asked that many seconds before the benchmark's question time (0 = on its last frame).
# sb | ovo: the benchmark's own prompt, or the multiple-choice wording of the OVO-Bench runs.
# questions per task: test mode, only the first N questions of each task type; 0 or absent = all 2,500.
# Safe to run again: answered questions are skipped. Needs the OVO-Bench root (evaluation/ovo_bench/setup_root.sh).
set -uo pipefail
size=${1:?model}; weights=${2:?weights file}; lead=${3:-10}; prompt=${4:-sb}; per=${5:-0}
if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then here=$SLURM_SUBMIT_DIR/evaluation/streamingbench; else here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
. "$here/../../env.sh"
streamoda_model "$size" || exit 2
X=$STREAMODA_WORK/streamingbench_runs; T=$STREAMODA_SB_DATA; SB=$STREAMODA_SB_SRC
gpu=${CUDA_VISIBLE_DEVICES:-}; [[ $gpu =~ ^[0-9]+$ ]] || { echo "CUDA_VISIBLE_DEVICES must hold exactly one GPU index"; exit 2; }
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [[ ${used:-99999} -gt 2000 ]]; then echo "GPU $gpu is already in use ($used MiB): not starting"; exit 8; fi
[[ $per != 0 || $(ls "$T/videos" | grep -c '_real\.mp4$') == 500 ]] || { echo "not all 500 videos are unpacked"; exit 3; }
export PYTHONPATH=$PYTHONPATH:$STREAMODA_REPO/evaluation/ovo_bench
export STREAMODA_MODEL_DIR=$MODEL_DIR STREAMODA_WEIGHTS=$weights
STREAMODA_WEIGHTS_SHA256=$(sha256sum "$weights" | cut -d' ' -f1) || exit 2
export STREAMODA_WEIGHTS_SHA256
NODE_TMP=${TMPDIR:-/tmp}/streamoda_sb_${SLURM_JOB_ID:-$$}
export TMPDIR=$NODE_TMP/tmp STREAMO_AVI_REPAIR_LOG_DIR=$X/avi_logs
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$NODE_TMP/tmp" "$NODE_TMP/frames" "$X/logs" "$X/output" "$X/results"
tag=sb_${size}_lead${lead}_${prompt}_final$([[ $per != 0 ]] && echo "_first${per}")
n=6; pids=()
echo "$(date -u +%FT%TZ) RUN START $tag: $MODEL_LABEL, weights $weights ($STREAMODA_WEIGHTS_SHA256), $n workers on GPU $gpu"
cd "$STREAMODA_REPO/evaluation/ovo_bench" || exit 5
for i in $(seq 0 $((n - 1))); do
  "$STREAMODA_PYTHON" "$here/run_sb.py" --root "$STREAMODA_OVO_ROOT" --sb-src "$SB" --questions "$SB/data/questions_real.json" \
     --videos "$T/videos" --gpu "$gpu" --name "${tag}_s${i}of${n}" --out "$X/output" --frame-cache "$NODE_TMP/frames" --label "$MODEL_LABEL" \
     --lead "$lead" --prompt "$prompt" --per-task "$per" --shard "$i/$n" > "$X/logs/${tag}_s${i}of${n}.log" 2>&1 &
  pids+=($!); sleep 5
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "$(date -u +%FT%TZ) RUN ENDED $tag rc=$rc"
grep -h -E "weights verified|THREE MODEL|Traceback" "$X"/logs/${tag}_s*of${n}.log | cut -c1-200 | sort | uniq -c | head
if (( rc == 0 )); then
  python3 -I "$here/score_sb.py" "$SB/data/questions_real.json" "$X/output" "$tag" "$n" "$X/results/score_report_$tag.json" | tee "$X/results/score_output_$tag.txt" || rc=1
fi
rm -rf "$NODE_TMP"
echo "$(date -u +%FT%TZ) ENDED rc=$rc"
exit $rc
