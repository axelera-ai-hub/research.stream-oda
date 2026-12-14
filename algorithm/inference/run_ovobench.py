#!/usr/bin/env python3
"""OVO-Bench runner of the base streaming evaluator.

Default is a single EPM debug sample:
    task=EPM, id=0

Examples:
    # Default EPM debug sample
    python run_ovobench.py --checkpoint "$CHECKPOINT"

    # Run one different subtask
    python run_ovobench.py --checkpoint "$CHECKPOINT" --task SSR

    # Run several subtasks in one process
    python run_ovobench.py --checkpoint "$CHECKPOINT" --task EPM ASI HLD
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from types import SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(os.environ["STREAMINGVLM_ROOT"])
PROJECT_ROOT = ROOT / "streamoadaptive2.0"
EVAL_ROOT = PROJECT_ROOT / "evaluation/ovo_bench"
OVO_ROOT = ROOT / "archive/OVO-Bench"
PYTHON_BIN = ROOT / ".venv/bin/python"

DEFAULT_ANNO = OVO_ROOT / "data/ovo_bench_new.json"

MODEL_NAME = "StreamoAdaptive2Qwen25"
MAX_CONTEXT_TOKENS = 22_000
WINDOW_MAX_RECORDS_DEFAULT = 60
WINDOW_MAX_RECORDS_BACKWARD = 30
MAX_NEW_TOKENS = 64
MIN_PIXELS = 3136
MAX_PIXELS = 100352

BACKWARD_TASKS = {"EPM", "ASI", "HLD"}
REALTIME_TASKS = {"OCR", "ACR", "ATR", "STU", "FPD", "OJR"}
FORWARD_TASKS = {"REC", "SSR", "CRR"}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def task_mode(tasks: list[str]) -> str:
    upper = {task.upper() for task in tasks}
    if upper <= BACKWARD_TASKS:
        return "backward"
    if upper <= REALTIME_TASKS:
        return "realtime"
    if upper <= FORWARD_TASKS:
        return "forward"
    return "mixed"


def use_no_early_stop(args: argparse.Namespace) -> bool:
    if args.no_early_stop:
        return True
    return False


def build_env(
    gpu: int,
    window_max_records: int,
    use_system_prompt: bool = False,
    system_prompt: str = "",
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    rebase_window_ts: bool = True,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONPATH": f"{EVAL_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(EVAL_ROOT),
            "STREAMO_MAX_LENGTH": str(max_context_tokens),
            "OVO_STREAMO_MAX_CONTEXT_TOKENS": str(max_context_tokens),
            "OVO_STREAMO_WINDOW_MAX_RECORDS": str(window_max_records),
            "OVO_STREAMO_SYSTEM_PROMPT": system_prompt,
            "OVO_STREAMO_USE_SYSTEM_PROMPT": "1" if use_system_prompt else "0",
            "OVO_STREAMO_MODEL_PREQUERY": "0",
            "OVO_STREAMO_KV_CACHE": "0",
            "OVO_STREAMO_REBASE_WINDOW_TS": "1" if rebase_window_ts else "0",
            "OVO_STREAMO_CRR_PREQUERY_MAX_ROUNDS": "0",
            "OVO_STREAMO_CRR_PROMPT_STYLE": "official_anobyes",
            "OVO_STREAMO_CRR_INVERT_LETTERS": "1",
            "OVO_STREAMO_CRR_USE_EXPLICIT_YESNO": "1",
            "MIN_PIXELS": str(MIN_PIXELS),
            "MAX_PIXELS": str(MAX_PIXELS),
        }
    )
    return env


@contextlib.contextmanager
def temporary_runtime_context(cwd: Path, env: dict[str, str]):
    old_cwd = Path.cwd()
    old_env = os.environ.copy()
    try:
        os.chdir(cwd)
        os.environ.clear()
        os.environ.update(env)
        yield
    finally:
        os.environ.clear()
        os.environ.update(old_env)
        os.chdir(old_cwd)


def ensure_ovo_import_path() -> None:
    for path in (str(EVAL_ROOT), str(EVAL_ROOT / "models")):
        if path not in sys.path:
            sys.path.insert(0, path)
    eval_root_str = str(EVAL_ROOT)
    for name, module in list(sys.modules.items()):
        if not (name == "constant" or name == "models" or name.startswith("models.") or name == "utils" or name.startswith("utils.")):
            continue
        module_file = getattr(module, "__file__", "") or ""
        if module_file and not module_file.startswith(eval_root_str):
            del sys.modules[name]


def verify_local_eval_package() -> None:
    required = [
        EVAL_ROOT / "constant.py",
        EVAL_ROOT / "models/StreamoAdaptive2Qwen25.py",
        EVAL_ROOT / "models/StreamoQwen35.py",
        EVAL_ROOT / "models/StreamoQwen35QStart.py",
        EVAL_ROOT / "utils/OVOBench.py",
        EVAL_ROOT / "utils/OVOBenchScore.py",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(str(path))


def build_eval_args(
    args: argparse.Namespace,
    tasks: list[str],
    out_dir: Path,
    start_at_query: int,
    backward_pre_context: int,
    realtime_pre_context: int,
    window_max_records: int,
    rebase_window_ts: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        anno_path=str(args.anno_path),
        video_dir=str(OVO_ROOT / "data/src_videos"),
        chunked_dir=str(OVO_ROOT / "data/chunked_videos"),
        result_dir=str(out_dir / "results"),
        mode="offline",
        task=tasks,
        ids=list(args.ids),
        model=MODEL_NAME,
        save_results=True,
        gpt_api=None,
        gemini_project=None,
        model_path=str(args.checkpoint),
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.0,
        video_max_frames=window_max_records,
        video_max_pixels=MAX_PIXELS,
        max_rounds=window_max_records,
        debug_dir=str(out_dir / "debug") if args.debug else "",
        streamo_trace_jsonl=1 if args.debug else 0,
        streamo_log_every_step=1 if args.log_every_step else 0,
        streamo_force_start_at_target=0,
        streamo_no_early_stop=1 if use_no_early_stop(args) else 0,
        streamo_disable_fallback=1,
        streamo_max_answer_wait_seconds="",
        streamo_target_window_before_seconds="",
        streamo_target_window_after_seconds="",
        streamo_use_source_for_realtime=1,
        streamo_realtime_use_chunk_endpoint=1,
        streamo_use_source_for_backward=1,
        streamo_realtime_pre_context_seconds=str(realtime_pre_context),
        streamo_realtime_answer_wait_seconds=10,
        streamo_backward_pre_context_seconds=str(backward_pre_context),
        streamo_backward_answer_wait_seconds=10,
        streamo_start_at_query=start_at_query,
        streamo_adapt_to_training=0,
        streamo_forward_adapt_to_training=0,
        streamo_rebase_window_ts=rebase_window_ts,
        crr_prompt_style=args.crr_prompt_style,
        crr_invert_letters=args.crr_invert_letters,
        mc_prompt_style=args.mc_prompt_style,
        oracle_event_control=1 if args.oracle_event_control else 0,
        oracle_event_window_before_seconds=args.oracle_event_window_before,
        oracle_event_window_after_seconds=args.oracle_event_window_after,
        oracle_force_start_at_event_end=0,
        oracle_force_low_outside=1 if args.oracle_force_low_outside else 0,
        simplestream_recent_frames=4,
        simplestream_fps=1.0,
    )


def configure_streamo_env(eval_args: SimpleNamespace) -> None:
    os.environ["OVO_STREAMO_TRACE_JSONL"] = str(eval_args.streamo_trace_jsonl)
    os.environ["OVO_STREAMO_LOG_EVERY_STEP"] = str(eval_args.streamo_log_every_step)
    os.environ["OVO_STREAMO_FORCE_START_AT_TARGET"] = str(eval_args.streamo_force_start_at_target)
    os.environ["OVO_STREAMO_NO_EARLY_STOP"] = str(eval_args.streamo_no_early_stop)
    os.environ["OVO_STREAMO_DISABLE_FALLBACK"] = str(eval_args.streamo_disable_fallback)
    os.environ["OVO_STREAMO_ADAPT_TO_TRAINING"] = str(eval_args.streamo_adapt_to_training)
    os.environ["OVO_STREAMO_FORWARD_ADAPT_TO_TRAINING"] = str(eval_args.streamo_forward_adapt_to_training)
    os.environ["OVO_STREAMO_REBASE_WINDOW_TS"] = str(eval_args.streamo_rebase_window_ts)
    os.environ["OVO_STREAMO_CRR_PROMPT_STYLE"] = str(getattr(eval_args, "crr_prompt_style", "official_anobyes"))
    os.environ["OVO_STREAMO_CRR_INVERT_LETTERS"] = str(getattr(eval_args, "crr_invert_letters", "1"))
    os.environ["OVO_STREAMO_MC_PROMPT_STYLE"] = str(getattr(eval_args, "mc_prompt_style", ""))
    os.environ["OVO_STREAMO_CRR_USE_EXPLICIT_YESNO"] = "1"
    os.environ["OVO_STREAMO_ORACLE_EVENT_CONTROL"] = str(getattr(eval_args, "oracle_event_control", 0))
    os.environ["OVO_STREAMO_ORACLE_EVENT_WINDOW_BEFORE_SECONDS"] = str(getattr(eval_args, "oracle_event_window_before_seconds", 5.0))
    os.environ["OVO_STREAMO_ORACLE_EVENT_WINDOW_AFTER_SECONDS"] = str(getattr(eval_args, "oracle_event_window_after_seconds", 0.0))
    os.environ["OVO_STREAMO_ORACLE_FORCE_START_AT_EVENT_END"] = "0"
    os.environ["OVO_STREAMO_ORACLE_FORCE_LOW_OUTSIDE"] = str(getattr(eval_args, "oracle_force_low_outside", 1))


def build_annotations(eval_args: SimpleNamespace) -> dict[str, list[dict]]:
    with open(eval_args.anno_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    backward_anno: list[dict] = []
    realtime_anno: list[dict] = []
    forward_anno: list[dict] = []
    keep_ids = {str(id_) for id_ in getattr(eval_args, "ids", [])}

    for item in annotations:
        if item["task"] not in eval_args.task:
            continue
        if keep_ids and str(item.get("id")) not in keep_ids:
            continue
        anno = dict(item)
        anno["video"] = os.path.join(eval_args.video_dir, item["video"])
        if anno["task"] in BACKWARD_TASKS:
            backward_anno.append(anno)
        elif anno["task"] in REALTIME_TASKS:
            realtime_anno.append(anno)
        elif anno["task"] in FORWARD_TASKS:
            forward_anno.append(anno)

    return {"backward": backward_anno, "realtime": realtime_anno, "forward": forward_anno}


def run_inference(eval_args: SimpleNamespace) -> None:
    ensure_ovo_import_path()
    configure_streamo_env(eval_args)
    os.makedirs(eval_args.result_dir, exist_ok=True)
    if eval_args.debug_dir:
        os.makedirs(eval_args.debug_dir, exist_ok=True)

    from models.StreamoAdaptive2Qwen25 import EvalStreamoAdaptive2Qwen25

    print(f"Inference Model: {eval_args.model}; Task: {eval_args.task}")
    print(
        "Streamo debug env: "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')} "
        f"TRACE_JSONL={os.environ.get('OVO_STREAMO_TRACE_JSONL')} "
        f"NO_EARLY_STOP={os.environ.get('OVO_STREAMO_NO_EARLY_STOP')} "
        f"DISABLE_FALLBACK={os.environ.get('OVO_STREAMO_DISABLE_FALLBACK')} "
        f"START_AT_QUERY={eval_args.streamo_start_at_query} "
        f"REBASE_WINDOW_TS={eval_args.streamo_rebase_window_ts} "
        f"WINDOW_MAX_RECORDS={os.environ.get('OVO_STREAMO_WINDOW_MAX_RECORDS')} "
        f"CRR_PROMPT_STYLE={os.environ.get('OVO_STREAMO_CRR_PROMPT_STYLE')} "
        f"CRR_INVERT_LETTERS={os.environ.get('OVO_STREAMO_CRR_INVERT_LETTERS')}"
    )

    model = EvalStreamoAdaptive2Qwen25(eval_args)
    model.eval(build_annotations(eval_args), eval_args.task, eval_args.mode)


def run_score(eval_args: SimpleNamespace) -> None:
    ensure_ovo_import_path()
    from utils.OVOBenchScore import OVOBenchOfflineScore

    model_result_dir = Path(eval_args.result_dir) / eval_args.model
    if not model_result_dir.exists():
        raise FileNotFoundError(str(model_result_dir))

    results = {"backward": [], "realtime": [], "forward": []}
    for result_path in sorted(model_result_dir.glob("*.json")):
        with result_path.open("r", encoding="utf-8") as f:
            result = json.load(f)
        results["backward"] += result["backward"]
        results["realtime"] += result["realtime"]
        results["forward"] += result["forward"]

    score_args = SimpleNamespace(model=eval_args.model, mode=eval_args.mode, result_dir=eval_args.result_dir)
    OVOBenchOfflineScore(score_args, results).score()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", default=["EPM"], help="OVO task(s), e.g. CRR or EPM ASI HLD.")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--anno-path", type=Path, default=DEFAULT_ANNO)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--id", dest="ids", action="append", default=["0"], help="Restrict evaluation to one sample id. Repeat for multiple ids.")
    parser.add_argument("--all-ids", action="store_true", help="Ignore the debug default id filter and run all samples for the selected task(s).")
    parser.add_argument("--no-early-stop", action="store_true", help="Continue streaming through all scheduled checkpoints instead of stopping after a correct positive CRR answer.")
    parser.add_argument("--debug", action="store_true", default=True, help="Write per-sample debug traces and JSONL stream steps.")
    parser.add_argument("--no-debug", dest="debug", action="store_false", help="Disable per-sample debug traces.")
    parser.add_argument("--log-every-step", action="store_true", default=True, help="Print each stream step to stdout/run.log.")
    parser.add_argument("--no-log-every-step", dest="log_every_step", action="store_false", help="Disable per-step stdout/run.log printing.")
    parser.add_argument("--crr-prompt-style", default="official_anobyes", help="CRR prompt style: official_anobyes, bare/question_only, training.")
    parser.add_argument("--crr-invert-letters", default="1", help="Whether to invert CRR Yes/No letters for official_anobyes scoring.")
    parser.add_argument("--mc-prompt-style", default="streamo", help="Multichoice prompt style. Use 'streamo' for Streamo EPM/HLD/etc prompt.")
    parser.add_argument("--window-max-records", type=int, default=None, help="Override the per-prompt streaming window record cap. Use 0 for token-budget-only windowing.")
    parser.add_argument("--max-context-tokens", type=int, default=MAX_CONTEXT_TOKENS, help="Override STREAMO_MAX_LENGTH/OVO_STREAMO_MAX_CONTEXT_TOKENS.")
    parser.add_argument("--rebase-window-ts", action="store_true", default=True, help="Rebase timestamps in the retained streaming window to start at 0.")
    parser.add_argument("--no-rebase-window-ts", dest="rebase_window_ts", action="store_false", help="Keep original timestamps in the retained streaming window.")
    parser.add_argument("--adaptive-system-prompt", action="store_true", help="Enable the Streamo system prompt for base-model prompting.")
    parser.add_argument("--system-prompt", default="", help="Override the default Streamo system prompt text when --adaptive-system-prompt is set.")
    parser.add_argument("--oracle-event-control", action="store_true", help="Force oracle sense_hi during GT event intervals and optionally force <|start|> at event end.")
    parser.add_argument("--oracle-event-window-before", type=float, default=5.0, help="Fallback oracle window before realtime for tasks without explicit start/end.")
    parser.add_argument("--oracle-event-window-after", type=float, default=0.0, help="Fallback oracle window after realtime for tasks without explicit start/end.")
    parser.add_argument("--oracle-force-start-at-event-end", action="store_true", default=False, help="Ignored by the direct-answer decoder.")
    parser.add_argument("--no-oracle-force-start-at-event-end", dest="oracle_force_start_at_event_end", action="store_false")
    parser.add_argument("--oracle-force-low-outside", action="store_true", default=True, help="Force sense_lo outside oracle event intervals.")
    parser.add_argument("--no-oracle-force-low-outside", dest="oracle_force_low_outside", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.all_ids:
        args.ids = []
    tasks = [task.upper() for task in args.task]
    mode = task_mode(tasks)
    run_name = args.run_name or f"ovobench_{mode}_{'_'.join(tasks)}_{utc_stamp()}"
    out_dir = PROJECT_ROOT / "output" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in (args.checkpoint, args.anno_path):
        if not path.exists():
            raise FileNotFoundError(str(path))
    verify_local_eval_package()

    start_at_query = 0 if mode == "backward" else 1
    window_max_records = WINDOW_MAX_RECORDS_BACKWARD if mode == "backward" else WINDOW_MAX_RECORDS_DEFAULT
    if args.window_max_records is not None:
        window_max_records = args.window_max_records
    # Backward OVO must be evaluated as a real streaming prefix around the
    # target. A zero pre-context degenerates EPM/ASI/HLD into a single frame and
    # makes the trajectory/debug output meaningless.
    backward_pre_context = window_max_records - 1 if mode in {"backward", "mixed"} else 0
    realtime_pre_context = 0 if mode == 'realtime' else (0 if mode == 'forward' else 99_999)

    metadata = {
        "run_name": run_name,
        "checkpoint": str(args.checkpoint),
        "annotation": str(args.anno_path),
        "tasks": " ".join(tasks),
        "ids": " ".join(args.ids),
        "mode": mode,
        "gpu": str(args.gpu),
        "model": MODEL_NAME,
        "media_mode": "image_frames",
        "max_context_tokens": str(args.max_context_tokens),
        "window_max_records": str(window_max_records),
        "rebase_window_ts": str(int(args.rebase_window_ts)),
        "min_pixels": str(MIN_PIXELS),
        "max_pixels": str(MAX_PIXELS),
        "max_new_tokens": str(MAX_NEW_TOKENS),
        "no_early_stop": str(int(use_no_early_stop(args))),
        "debug": str(int(args.debug)),
        "log_every_step": str(int(args.log_every_step)),
        "start_at_query": str(start_at_query),
        "crr_prompt_style": args.crr_prompt_style,
        "crr_invert_letters": args.crr_invert_letters,
        "crr_use_explicit_yesno": "1",
        "mc_prompt_style": args.mc_prompt_style,
        "adaptive_system_prompt": str(int(args.adaptive_system_prompt)),
        "system_prompt_override": str(int(bool(args.system_prompt))),
        "oracle_event_control": str(int(args.oracle_event_control)),
        "oracle_event_window_before_seconds": str(args.oracle_event_window_before),
        "oracle_event_window_after_seconds": str(args.oracle_event_window_after),
        "oracle_force_start_at_event_end": str(int(args.oracle_force_start_at_event_end)),
        "oracle_force_low_outside": str(int(args.oracle_force_low_outside)),
        "backward_pre_context_seconds": str(backward_pre_context),
        "realtime_pre_context_seconds": str(realtime_pre_context),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "metadata.txt").write_text("".join(f"{k}={v}\n" for k, v in metadata.items()), encoding="utf-8")

    eval_args = build_eval_args(
        args,
        tasks,
        out_dir,
        start_at_query,
        backward_pre_context,
        realtime_pre_context,
        window_max_records,
        int(args.rebase_window_ts),
    )

    print(f"output={out_dir}")
    print(f"run_inference(task={tasks}, checkpoint={args.checkpoint})")
    print("run_score()")
    if args.dry_run:
        return 0

    env = build_env(
        args.gpu,
        window_max_records,
        args.adaptive_system_prompt,
        args.system_prompt,
        args.max_context_tokens,
        args.rebase_window_ts,
    )
    with temporary_runtime_context(cwd=EVAL_ROOT, env=env):
        with (out_dir / "run.log").open("w", encoding="utf-8") as log:
            tee = Tee(sys.stdout, log)
            with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                print(f"[start] {datetime.now(timezone.utc).isoformat()} output={out_dir}")
                run_inference(eval_args)
                run_score(eval_args)
                print(f"[done] {datetime.now(timezone.utc).isoformat()} output={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
