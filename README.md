# StreamODA

**Adaptive Frame-Rate Sensing for Real-Time Streaming Vision-Language Models**

This repository contains the training plug-ins, label preparation tools, evaluation code
and final results for the Qwen3.5 models in the paper. Each frame produces a sensing token
and either silence or an answer. The last sensing token of each second sets the sampling
rate for the next second. The high rate samples at 0.0, 0.3 and 0.7 seconds. The low rate
samples at 0.0 seconds.

## Results

All scores are percentages. The first three metrics are from OVO-Bench (Table 1).
StreamingBench uses the final-choice protocol (Table 2).

| Model | Step | Real-time | Forward | Average | StreamingBench | Correct |
|---|---:|---:|---:|---:|---:|---:|
| StreamODA-2B | 3201 | 68.38 | 39.53 | 53.95 | 71.36 | 1784/2500 |
| StreamODA-4B | 3151 | 71.69 | 46.54 | 59.11 | 74.68 | 1867/2500 |
| StreamODA-9B | 3151 | 72.45 | 42.74 | 57.60 | 80.24 | 2006/2500 |

**[OVO-Bench](results/ovo_bench)** uses the learned sensing policy on 1,009 episodes.
Real-time averages the six task accuracies over 837 questions. Forward averages REC,
SSR and CRR over 172 episodes. Average gives equal weight to the two unrounded means.

**[StreamingBench](results/streamingbench)** covers Real-Time Visual Understanding.
We present the question 10 seconds before its timestamp within a 30-second window
ending at that timestamp. If the model has yet to produce a valid choice at the deadline,
we request an answer using the last available frame and the existing context. The
decoder forces the answer-start token and prevents immediate termination. The model
selects the option. No future frames are used. Accuracy is the total number correct
divided by 2,500. Two video read errors per model count as incorrect.

The JSON files contain counts for each task. Round directly from the counts when
formatting tables. Run `python3 tests/test_results.py` to verify the scores above.

## Layout

| Path | Contents |
|---|---|
| [env.sh](env.sh) | Model, data and output paths |
| [algorithm/trainer](algorithm/trainer) | Sensing loss, frame sampling, dataset registration, token lengths and DeepSpeed configuration |
| [algorithm/inference](algorithm/inference) | Streaming loop, sensing decisions and utilities adapted from OVO-Bench |
| [labels](labels) | Label builders, independent verifiers and row audits |
| [training](training) | Training launcher and held-out panel evaluation |
| [evaluation/ovo_bench](evaluation/ovo_bench) | Model adapter, episode sharding, smoke tests and scoring |
| [evaluation/streamingbench](evaluation/streamingbench) | Data preparation, deadline policy, inference and scoring |
| [results](results) | Per-task counts and checkpoint metrics |

## Setup

Use Linux, Python 3.11 or newer, and a CUDA environment with the Streamo training framework
based on ms-swift, PyTorch, Transformers with Qwen3.5 support, DeepSpeed and the video
dependencies. The training launcher checks the fast-path kernels. Set absolute paths
before invoking the launchers. Each launcher sources `env.sh`.

| Variable | Meaning |
|---|---|
| `STREAMODA_WORK` | Folder for runs, caches and evaluation outputs (required) |
| `STREAMO_FRAMEWORK` | Checkout of the Streamo framework, the folder that holds `swift/cli/main.py` (required) |
| `STREAMODA_PYTHON` | Python interpreter of the environment (default `python3`) |
| `STREAMODA_EXTRA_PYTHONPATH` | Optional folders with packages that are not installed in the environment, for example the Qwen3.5 fast-path kernels (fla-core 0.6.0, triton 3.9.0, causal-conv1d 1.7.0) |
| `STREAMODA_FRAME_CACHE` | 3 fps frame cache of the training videos |
| `STREAMODA_LABELS` | The final label file (see Labels) |
| `STREAMODA_MODEL_2B`, `_4B`, `_9B` | Local folders of the Qwen3.5 base models |
| `STREAMODA_OVO_ARCHIVE`, `STREAMODA_OVO_SCOPE`, `STREAMODA_OVO_MANIFEST` | OVO-Bench: the folder that holds `OVO-Bench/data/chunked_videos`, the list of evaluated episodes, and the media manifest (video metadata and REC chunk boundaries) |
| `STREAMODA_SB_SRC`, `STREAMODA_SB_DATA` | StreamingBench: the benchmark's `src` folder and a folder for its videos |

The launchers disable Hugging Face network access and clear the token variables.
The download script uses the network to retrieve the public StreamingBench dataset.

## Labels

The training labels are built in four steps from a base label file, which is derived from the Streamo-Instruct-465K
annotations. Each step reads its predecessor’s output, writes a new file and has an independent verifier.

| Step | Builder | Verifier | Output, as the scripts call it |
|---|---|---|---|
| 1 | `build_event_spans.py`: high-rate sensing over the whole event before each answer | `verify_event_spans.py` | `spans` (input: `base`) |
| 2 | `relocate_answers.py`: every answer on the frame of its original time | `verify_answer_times.py` | `timed` |
| 3 | `place_answer_frames.py`: every QA answer on a frame drawn with a fixed seed among the valid frames of its second | `verify_answer_frames.py` | `framed` |
| 4 | `extend_high_after_answer.py`: high-rate sensing continues after an answer while the annotated span runs on | `verify_high_after_answer.py` | `final` |

The usage line and the policy of each step are at the top of its file. `token_length.py` computes the token length
of a row as the trainer does. `audit_manifest.py` is the structural audit of a row that the verifiers import (pass
`labels/` as their audit code folder). Builders that record the sha256 of their input file check it, so they run as
they are only on the original data. Supply the label files, event spans and videos separately.

## Training

```bash
bash training/train.sh 4b
```

One epoch on the final labels, full fine-tuning of the language model with the vision tower and the aligner frozen,
learning rate 1e-5, at most 22,000 tokens per row, DeepSpeed ZeRO-3, seed 42, a checkpoint every 100 steps. The
launcher selects the batch settings by model size.

| Model | Base model | GPUs | Gradient accumulation |
|---|---|---|---|
| StreamODA-2B | Qwen3.5-2B | 3 | 21 |
| StreamODA-4B | Qwen3.5-4B | 4 | 16 |
| StreamODA-9B | Qwen3.5-9B | 4 | 16 |

The launcher refuses to start on an existing run folder, on a GPU in use, or when the label file or the base model
weights do not have the recorded sha256. Sensing and per-frame silence each have weight 1. Answer starts have weight 12.
The loss ignores silent frames preceding an answer in the same second.

`training/panel/` holds a held-out panel of NExT-GQA and TACoS clips from videos that no label row uses.
`build_panel.py` builds it, `eval_run.sh` streams it through a checkpoint, `score_panel.py` scores the traces.

## Evaluation

Use the repository root as the working directory. Supply the base model and a matching
checkpoint. For example, set `WEIGHTS` to the absolute path of the 4B checkpoint’s
`model.safetensors` file. Replace `4b` and the checkpoint path together for other sizes.

### OVO-Bench

Provide the archive, scope and media manifest listed above. The setup command creates
links and shards under `STREAMODA_WORK`. The launcher runs an 18-episode smoke test,
checks the output, then runs the full evaluation and scoring.

```bash
bash evaluation/ovo_bench/setup_root.sh
CUDA_VISIBLE_DEVICES=0 bash evaluation/ovo_bench/run.sh 4b "$WEIGHTS" streamoda4b learned
```

### StreamingBench

Run the setup command above once to link the shared inference code. Supply the benchmark
source tree and download and extract the 500 videos if needed.

```bash
bash evaluation/streamingbench/download_sb.sh
python3 -I evaluation/streamingbench/unpack_sb.py "$STREAMODA_SB_DATA/videos" "$STREAMODA_SB_DATA"/zips/*.zip
CUDA_VISIBLE_DEVICES=0 bash evaluation/streamingbench/run.sh 4b "$WEIGHTS" 10 sb
```

The last two arguments select the lead time and the benchmark prompt. The launcher
uses six workers on one GPU. Each worker records which questions required a final
decoding attempt. The scorer checks that every question appears exactly once.
To check the decoding rules on CPU in the evaluation environment, run
`python3 tests/test_deadline.py`.

Both launchers support Slurm submission with `sbatch` from the repository root.
Use a fresh output directory for each checkpoint. Resume a run with the same settings.

## External dependencies

Provide the Streamo framework, training data, frame caches, base models, trained
weights and benchmark assets separately. This release covers Qwen3.5-2B, 4B and 9B.
