#!/bin/bash
#SBATCH --job-name=streamoda-ovo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=16:00:00
# OVO-Bench for one checkpoint on one GPU: smoke test (18 episodes) -> automatic gate -> the 1,009 episodes of
# scope.json in 8 shards (3 workers share the GPU) -> scoring with the base evaluator's scorer.
# usage: bash evaluation/ovo_bench/run.sh <2b|4b|9b> <weights.safetensors> <run name> [setting ...]
#        sbatch evaluation/ovo_bench/run.sh ...          (submit from the repository root)
# Settings: learned (default), always_hi (HIGH token and HIGH frame rate forced), rate_hi, rate_lo (only the frame
# rate forced, the model writes its own sensing token). Safe to run again: finished groups are skipped.
# The GPU is the single index in CUDA_VISIBLE_DEVICES (Slurm sets it; set it by hand otherwise).
# STREAMODA_SMOKE_ONLY=1 stops after the smoke test and its gate.
set -u
size=${1:?model}; weights=${2:?weights file}; name=${3:?run name}; shift 3
settings=("$@"); [[ ${#settings[@]} -gt 0 ]] || settings=(learned)
if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then here=$SLURM_SUBMIT_DIR/evaluation/ovo_bench; else here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
. "$here/../../env.sh"
streamoda_model "$size" || exit 2
X=$STREAMODA_WORK/ovo_bench
gpu=${CUDA_VISIBLE_DEVICES:-}
[[ $gpu =~ ^[0-9]+$ ]] || { echo "CUDA_VISIBLE_DEVICES must hold exactly one GPU index"; exit 2; }
for s in "${settings[@]}"; do [[ $s == learned || $s == always_hi || $s == rate_hi || $s == rate_lo ]] || { echo "unknown setting $s"; exit 2; }; done
[[ -d $STREAMODA_OVO_ROOT/streamoadaptive2.0 && -s $X/shards/smoke.json ]] || { echo "run setup_root.sh first"; exit 2; }
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [[ ${used:-99999} -gt 2000 ]]; then echo "GPU $gpu is already in use ($used MiB): not starting"; exit 8; fi
export MODEL_DIR OVO_PREFIX=$name
export STREAMODA_WEIGHTS=$weights
export STREAMODA_WEIGHTS_SHA256=$(sha256sum "$weights" | cut -d' ' -f1)
export NODE_TMP=${TMPDIR:-/tmp}/streamoda_ovo_${SLURM_JOB_ID:-$$}
mkdir -p "$NODE_TMP/tmp" "$NODE_TMP/frames" "$X/logs" "$X/results"
echo "$(date -u +%FT%TZ) $MODEL_LABEL, weights $weights ($STREAMODA_WEIGHTS_SHA256), settings ${settings[*]}, GPU $gpu"

if [[ ! -e $X/SMOKE_PASSED_$name ]]; then
  echo "$(date -u +%FT%TZ) SMOKE TEST START"
  bash "$here/worker.sh" "$name" smoke "$X/shards/smoke.json" "$gpu" learned > "$X/logs/${name}_smoke.console" 2>&1
  rc=$?; cat "$X/logs/${name}_smoke.console"
  [[ $rc == 0 ]] || { echo "SMOKE TEST FAILED rc=$rc"; grep -E 'Traceback|Error|error' "$X/logs/${name}_smoke_learned_realtime.log" | tail -n 15 | cut -c1-300; exit 5; }
  python3 -I "$here/gate_smoke.py" "$X/output" "$X/logs" "${name}_smoke_learned" || exit 6
  for g in realtime forward; do python3 -I "$here/smoke_inspect.py" "$X/output/${name}_smoke_learned_$g" 1 | cut -c1-300 | grep -v 'silence in=' | head -n 30; done
  touch "$X/SMOKE_PASSED_$name"
fi
if [[ ${STREAMODA_SMOKE_ONLY:-0} == 1 ]]; then rm -rf "$NODE_TMP"; echo "$(date -u +%FT%TZ) ENDED after the smoke test"; exit 0; fi

rc=0
for policy in "${settings[@]}"; do
  echo "$(date -u +%FT%TZ) FULL RUN START: $policy, 3 workers on GPU $gpu"
  pids=()
  for lane in "0 3 6" "1 4 7" "2 5"; do
    ( r=0; for i in $lane; do
        bash "$here/worker.sh" "$name" "full_s${i}of8" "$X/shards/scope_shard${i}of8.json" "$gpu" "$policy" > "$X/logs/${name}_worker_s${i}of8_${policy}.console" 2>&1 || r=1
      done; exit $r ) &
    pids+=($!)
    sleep 5
  done
  prc=0; for p in "${pids[@]}"; do wait "$p" || prc=1; done
  echo "$(date -u +%FT%TZ) FULL RUN ENDED: $policy rc=$prc"
  cat "$X"/logs/${name}_worker_s*of8_"$policy".console
  if [[ $prc == 0 ]]; then
    OVO_MODEL_LABEL="$MODEL_LABEL $(basename "$(dirname "$weights")")" "$STREAMODA_PYTHON" -I "$here/score.py" "$STREAMODA_OVO_ROOT" "$X/output" full 8 "$X/results/score_report_${name}_$policy.json" "$policy" 2>&1 \
      | grep -v -i warning | tee "$X/results/score_output_${name}_$policy.txt"
  else rc=1; fi
done
# this run's own temporary folder (frame cache and tmp)
rm -rf "$NODE_TMP"
echo "$(date -u +%FT%TZ) ENDED rc=$rc"
exit $rc
