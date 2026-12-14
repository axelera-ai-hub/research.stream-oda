#!/usr/bin/env bash
# Trains one StreamODA model from its Qwen3.5 base model on the final label file: one epoch, full fine-tuning of the
# language model (vision tower and aligner frozen), DeepSpeed ZeRO-3, seed 42.
# usage: bash training/train.sh <2b|4b|9b> [run name]
# The three sizes use the same command; only the base model, the number of GPUs and the gradient accumulation
# differ, so that every optimizer step sees 63 or 64 clips:
#   2b   3 GPUs x 21 accumulation steps
#   4b   4 GPUs x 16 accumulation steps
#   9b   4 GPUs x 16 accumulation steps
# Refuses to start on an existing run folder, on a GPU that is in use, on a label file or base model whose
# checksum is not the recorded one, or without the Qwen3.5 fast-path kernels.
set -euo pipefail
launcher=$(realpath "${BASH_SOURCE[0]}")
size=${1:?usage: train.sh <2b|4b|9b> [run name]}
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
streamoda_model "$size"
case $size in
  2b) GPUS=0,1,2;   ACCUM=21; PORT=29713; FREE_GIB=350 ;;
  4b) GPUS=0,1,2,3; ACCUM=16; PORT=29711; FREE_GIB=350 ;;
  9b) GPUS=0,1,2,3; ACCUM=16; PORT=29719; FREE_GIB=700 ;;
esac
GPUS=${STREAMODA_TRAIN_GPUS:-$GPUS}
NAME=streamoda_$size
RUN=$STREAMODA_WORK/runs/${2:-qwen35_${size}_seed42}
PY=$STREAMODA_PYTHON
LABELS_SHA256=${STREAMODA_LABELS_SHA256:-66914ff69213b3fb6dabfa7c0d558eeba9d2cf889a02acf549b20414abd81295}

if [[ -e $RUN/LAUNCHED || -e $RUN/logging.jsonl ]]; then echo 'Refusing to relaunch or overwrite an existing training run'; exit 1; fi
for gpu in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  if (( used > 100 )); then echo "GPU $gpu is in use (${used} MiB); launch aborted"; exit 1; fi
done
mkdir -p "$RUN" "$STREAMODA_WORK/cache" "$STREAMODA_WORK/tmp"
cd "$STREAMODA_TRAINER"
"$PY" -I - "$STREAMODA_LABELS" "$LABELS_SHA256" "$MODEL_DIR" "$RUN" "$FREE_GIB" "$size" <<'PY'
import hashlib, shutil, sys
from pathlib import Path
data, data_sha, model, run, free_gib, size = sys.argv[1:7]
def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
assert sha(data) == data_sha, 'the label file is not the recorded one (set STREAMODA_LABELS_SHA256 for another file)'
weights = {
    '2b': {'model.safetensors-00001-of-00001.safetensors': 'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'},
    '4b': {'model.safetensors-00001-of-00002.safetensors': '26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61',
           'model.safetensors-00002-of-00002.safetensors': 'cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188'},
    '9b': {'model.safetensors-00001-of-00004.safetensors': 'db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e',
           'model.safetensors-00002-of-00004.safetensors': '31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330',
           'model.safetensors-00003-of-00004.safetensors': '7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec',
           'model.safetensors-00004-of-00004.safetensors': 'b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6'},
}[size]
for name, digest in weights.items():
    assert sha(Path(model) / name) == digest, f'base model weights are not the recorded ones: {name}'
assert shutil.disk_usage(run).free > int(free_gib) * 2 ** 30, 'not enough free disk for checkpoints'
print('Verified the label file and the base model weights', flush=True)
PY

export STREAMO_SENSING_SUPERVISION=dense STREAMOADAPTIVE2_DATASET="$STREAMODA_LABELS" STREAMOADAPTIVE2_DATASET_NAME="$NAME"
export STREAMO_INSTALL_SWIFT_HOOKS=1 STREAMO_RECORD_ACCEPTED_DATASET=1 STREAMO_METADATA_LENGTH=1 STREAMO_CACHE_IDENTITY=strict_source
export STREAMO_EXPECTED_ACCEPTED_IDS_SHA256=${STREAMODA_ACCEPTED_IDS_SHA256:-f24a0690d7262abda97e72e266ddb433a514b4af9e337ce929b6f7b3f32db1fd}
# loss: sensing weight 1; an answer start weighs 12, silence 1 per frame; silent frames before an answer inside its
# own second are ignored; the start-versus-silence margin is off
export STREAMO_LAMBDA_SENSE=1 STREAMO_SPEECH_TAG_MULTIPLIERS='<|start|>=12.0,<|append|>=1.0,<|carry|>=1.0'
export STREAMO_DIRECT_SPEECH_MULTIPLIER=12 STREAMO_DIRECT_SPEECH_MARGIN=2 STREAMO_DIRECT_SPEECH_MARGIN_LAMBDA=0 STREAMO_DISABLE_CUDNN_SDPA=1
export STREAMO_SILENCE_WEIGHT_MODE=per_frame STREAMO_SILENCE_MULTIPLIER=1 STREAMO_IGNORE_SILENCE_BEFORE_ANSWER=1
export STREAMING_VIDEO_COMPACT_VIDEO=1 STREAMING_VIDEO_LAZY_FRAMES=1
export STREAMING_VIDEO_ENABLE_MEMORY_CACHE=1 STREAMING_VIDEO_NUM_WORKERS=8 STREAMOADAPTIVE2_MEDIA_MODE=image_frames
n=$(tr ',' '\n' <<< "$GPUS" | wc -l)
export CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$((n)) MASTER_PORT=$PORT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_DATASETS_CACHE=$STREAMODA_WORK/cache/hf_datasets_$(basename "$RUN")
export TMPDIR=$STREAMODA_WORK/tmp TORCH_EXTENSIONS_DIR="$RUN/torch_extensions"
export STREAMO_FILTER_LOG_DIR="$RUN/filter_logs" STREAMO_AVI_REPAIR_LOG_DIR="$RUN/avi_timeline_logs"

"$PY" -c 'import transformers.models.qwen3_5.modeling_qwen3_5 as m, triton; assert m.is_fast_path_available, "fast path not available"; print("fast path active, triton", triton.__version__)'

{ echo "launched_utc=$(date -u +%FT%TZ)"; echo "model=$MODEL_DIR"; echo "gpus=$GPUS"; echo "gradient_accumulation_steps=$ACCUM"
  echo "launcher_sha256=$(sha256sum "$launcher" | cut -d' ' -f1)"; echo "labels_sha256=$LABELS_SHA256"; } > "$RUN/LAUNCHED"

exec "$PY" "$STREAMO_FRAMEWORK/swift/cli/main.py" sft \
  --model "$MODEL_DIR" --model_type qwen3_5_vl --use_hf true \
  --dataset "$NAME" --custom_register_path "$STREAMODA_TRAINER/sensing_loss.py" "$STREAMODA_TRAINER/register_dataset.py" "$STREAMODA_TRAINER/qwen35_load_fix.py" \
  --new_special_tokens "$STREAMODA_TRAINER/special_tokens.txt" --loss_type streamoda_loss \
  --train_type full --freeze_vit true --freeze_aligner true --torch_dtype bfloat16 \
  --attn_impl sdpa --padding_free false --use_logits_to_keep false --use_liger_kernel false \
  --average_tokens_across_devices false --gradient_checkpointing true \
  --learning_rate 1e-5 --warmup_ratio 0.03 --max_length 22000 --num_train_epochs 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps "$ACCUM" --optim adamw_torch_fused \
  --dataset_num_proc 8 --dataloader_num_workers 2 --dataloader_persistent_workers true \
  --dataloader_pin_memory false --dataloader_prefetch_factor 1 --ddp_find_unused_parameters false \
  --split_dataset_ratio 0 --truncation_strategy delete --strict true --lazy_tokenize false \
  --seed 42 --data_seed 42 --deepspeed "$STREAMODA_TRAINER/zero3_gather_save.json" \
  --save_steps 100 --save_total_limit 3 --logging_steps 1 --report_to none \
  --system '' --add_version false --output_dir "$RUN"
