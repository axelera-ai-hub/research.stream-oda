# StreamODA environment. Sourced by every script of this repository; never executed.
# Set the variables of the first block (export them before calling a script, or edit the defaults here).
# Nothing in this repository contains a machine path: every location comes from these variables.

# ---- locations you provide -------------------------------------------------------------------------------------
: "${STREAMODA_WORK:?set STREAMODA_WORK to a folder for runs, caches and evaluation outputs}"
# Python interpreter of the environment (ms-swift based Streamo framework, transformers, deepspeed installed)
STREAMODA_PYTHON=${STREAMODA_PYTHON:-python3}
# checkout of the Streamo training framework (the folder that holds swift/cli/main.py)
: "${STREAMO_FRAMEWORK:?set STREAMO_FRAMEWORK to the Streamo framework checkout}"
# optional, colon separated: folders with packages that are not installed in the environment itself, for example
# the Qwen3.5 fast-path kernels (fla-core 0.6.0, triton 3.9.0, causal-conv1d 1.7.0)
STREAMODA_EXTRA_PYTHONPATH=${STREAMODA_EXTRA_PYTHONPATH:-}
# 3 fps frame cache of the training videos, and the final label file (see labels/)
STREAMODA_FRAME_CACHE=${STREAMODA_FRAME_CACHE:-$STREAMODA_WORK/compact_video_cache_3fps}
STREAMODA_LABELS=${STREAMODA_LABELS:-$STREAMODA_WORK/labels/train.final.jsonl}
# base models (local folders, Hugging Face layout)
STREAMODA_MODEL_2B=${STREAMODA_MODEL_2B:-$STREAMODA_WORK/models/Qwen3.5-2B}
STREAMODA_MODEL_4B=${STREAMODA_MODEL_4B:-$STREAMODA_WORK/models/Qwen3.5-4B}
STREAMODA_MODEL_9B=${STREAMODA_MODEL_9B:-$STREAMODA_WORK/models/Qwen3.5-9B}
# OVO-Bench: the folder that holds OVO-Bench/data/chunked_videos, the list of evaluated episodes and the media manifest
STREAMODA_OVO_ARCHIVE=${STREAMODA_OVO_ARCHIVE:-$STREAMODA_WORK/archive}
STREAMODA_OVO_SCOPE=${STREAMODA_OVO_SCOPE:-$STREAMODA_WORK/ovo_bench/scope.json}
STREAMODA_OVO_MANIFEST=${STREAMODA_OVO_MANIFEST:-$STREAMODA_WORK/ovo_bench/media_manifest.json}
# StreamingBench: the benchmark's src folder (holds data/questions_real.json) and a folder for its videos
STREAMODA_SB_SRC=${STREAMODA_SB_SRC:-$STREAMODA_WORK/StreamingBench/src}
STREAMODA_SB_DATA=${STREAMODA_SB_DATA:-$STREAMODA_WORK/streamingbench}

# ---- derived, do not edit --------------------------------------------------------------------------------------
STREAMODA_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STREAMODA_TRAINER=$STREAMODA_REPO/algorithm/trainer
STREAMODA_OVO_ROOT=$STREAMODA_WORK/ovo_bench/root
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export STREAMING_VIDEO_FRAME_DIR=$STREAMODA_FRAME_CACHE
export STREAMING_VIDEO_FRAME_TOLERANCE=0 STREAMING_VIDEO_FPS=3 IMAGE_MIN_TOKEN_NUM=4 IMAGE_MAX_TOKEN_NUM=98
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HF=true PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=${STREAMODA_EXTRA_PYTHONPATH:+$STREAMODA_EXTRA_PYTHONPATH:}$STREAMODA_TRAINER:$STREAMO_FRAMEWORK
export HF_HOME=$STREAMODA_WORK/cache/hf MODELSCOPE_CACHE=$STREAMODA_WORK/cache/modelscope XDG_CACHE_HOME=$STREAMODA_WORK/cache/xdg
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$STREAMODA_WORK/cache/triton}
export STREAMODA_EVAL_PANEL=$STREAMODA_REPO/training/panel/eval_panel.py

# streamoda_model <2b|4b|9b>: sets MODEL_DIR and MODEL_LABEL
streamoda_model() {
  case ${1:-} in
    2b) MODEL_DIR=$STREAMODA_MODEL_2B; MODEL_LABEL=StreamODA-2B ;;
    4b) MODEL_DIR=$STREAMODA_MODEL_4B; MODEL_LABEL=StreamODA-4B ;;
    9b) MODEL_DIR=$STREAMODA_MODEL_9B; MODEL_LABEL=StreamODA-9B ;;
    *) echo "model must be 2b, 4b or 9b"; return 2 ;;
  esac
}
