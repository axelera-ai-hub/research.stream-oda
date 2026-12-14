#!/usr/bin/env python3
"""StreamingBench Real-Time Visual Understanding for the StreamODA Qwen3.5 checkpoints.

Use up to 30 seconds ending at the question timestamp. Ask 10 seconds
before that deadline by default. Accept the first valid option. If needed,
request an answer on the last available frame with the same visual context.
Greedy decoding uses at most 64 new tokens and 60 records under 22,000 tokens.
A missing or invalid answer counts as incorrect. No future frames are used.
Resumable: answered questions are skipped. Read-only on videos, weights and the benchmark files.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, ast, collections, hashlib, json, os, sys, time


def sb_prompt_template(sb_src):
    """PROMPT_TEMPLATE of the benchmark's StreamingBench.py, read without importing it (it needs ffmpeg)."""
    path = Path(sb_src) / "benchmark/StreamingBench.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROMPT_TEMPLATE":
            return ast.literal_eval(node.value), hashlib.sha256(path.read_bytes()).hexdigest()
    raise SystemExit("PROMPT_TEMPLATE not found")


def seconds(stamp):
    return sum(int(x) * 60 ** i for i, x in enumerate(reversed(stamp.split(":"))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="folder with streamoadaptive2.0/evaluation/ovo_bench")
    p.add_argument("--sb-src", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame-cache", type=Path, required=True)
    p.add_argument("--label", required=True, help="model label written to the outputs")
    p.add_argument("--lead", type=float, default=10.0)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--prompt", choices=["sb", "ovo"], default="sb")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--per-task", type=int, default=0, help="test mode: only the first N questions of each task type whose video is on disk")
    a = p.parse_args()
    if a.lead < 0 or a.window < 1 or a.per_task < 0:
        p.error("lead and per-task must be nonnegative and window must be positive")
    root = a.root.resolve()
    out = a.out / a.name
    (out / "debug").mkdir(parents=True, exist_ok=True)
    frame_cache = a.frame_cache / a.name
    frame_cache.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "STREAMINGVLM_ROOT": str(root), "CUDA_VISIBLE_DEVICES": str(a.gpu), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OVO_STREAMO_KV_CACHE": "0", "OVO_STREAMO_FRAME_CACHE_DIR": str(frame_cache),
        "OVO_STREAMO_TRACE_JSONL": "0", "OVO_STREAMO_LOG_EVERY_STEP": "0", "OVO_STREAMO_FORCE_START_AT_TARGET": "0",
        "OVO_STREAMO_NO_EARLY_STOP": "0", "OVO_STREAMO_DISABLE_FALLBACK": "1", "OVO_STREAMO_ADAPT_TO_TRAINING": "0",
        "OVO_STREAMO_REBASE_WINDOW_TS": "1", "OVO_STREAMO_MC_PROMPT_STYLE": "streamo", "OVO_STREAMO_USE_SYSTEM_PROMPT": "0",
        "OVO_STREAMO_ORACLE_EVENT_CONTROL": "0", "OVO_STREAMO_WINDOW_MAX_RECORDS": "60",
        "OVO_STREAMO_MAX_CONTEXT_TOKENS": "22000", "STREAMO_MAX_LENGTH": "22000",
        "OVO_STREAMO_MIN_POST_QUESTION_SECONDS": "0", "OVO_STREAMO_FORCE_FINAL_CHOICE_ON_TIMEOUT": "1"})
    for key in ["OVO_STREAMO_FORCE_SENSE", "STREAMODA_RATE_ONLY", "OVO_STREAMO_RANDOM_SEED", "OVO_STREAMO_SENSING_POLICY",
                "OVO_STREAMO_MAX_ANSWER_WAIT_SECONDS", "OVO_STREAMO_MODEL_PREQUERY",
                "OVO_STREAMO_SYSTEM_PROMPT"]:
        os.environ.pop(key, None)
    template, template_sha = sb_prompt_template(a.sb_src)

    # the questions, in the file's order; one item per question
    data = json.loads(a.questions.read_text())
    items = []
    for vi, entry in enumerate(data):
        for qi, q in enumerate(entry["questions"]):
            items.append(dict(key=f"{vi}:{qi}", video=os.path.basename(entry["video_path"]), **{k: q[k] for k in ("task_type", "question", "time_stamp", "answer", "options")}))
    total = len(items)
    if a.per_task:
        seen, keep = collections.Counter(), []
        for it in items:
            if seen[it["task_type"]] < a.per_task and (a.videos / it["video"]).exists():
                seen[it["task_type"]] += 1; keep.append(it)
        items = keep
    i, n = (int(x) for x in a.shard.split("/"))
    items = [it for k, it in enumerate(items) if k % n == i]
    missing = sorted({it["video"] for it in items if not (a.videos / it["video"]).exists()})
    if missing:
        raise SystemExit(f"{len(missing)} videos are not on disk, e.g. {missing[:3]}")
    results_path = out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line); done[r["key"]] = r
    print(f"[sb] {a.name}: {len(items)} questions in this shard of {total}; already answered {sum(it['key'] in done for it in items)}", flush=True)

    evalroot = root / "streamoadaptive2.0/evaluation/ovo_bench"
    sys.path.insert(0, str(evalroot)); sys.path.insert(0, str(evalroot / "models"))
    import ovo_adapter
    from models import StreamoQwen35 as base
    import final_adapter
    cls = final_adapter.StreamingBenchModel
    failures = {"n": 0}
    original_generate = cls._generate_turn

    def generate(self, *args, **kwargs):               # as in run_ovo.py: a failing model call is not an empty answer
        try:
            return original_generate(self, *args, **kwargs)
        except Exception:
            import traceback
            failures["n"] += 1
            with (out / "generation_errors.log").open("a") as f:
                f.write(f"--- {time.strftime('%FT%TZ', time.gmtime())} failure {failures['n']}\n{traceback.format_exc()}\n")
            if failures["n"] >= 3:
                print("[sb] THREE MODEL CALLS FAILED: stopping (see generation_errors.log)", flush=True)
                os._exit(13)
            raise
    cls._generate_turn = generate
    here = Path(__file__).resolve().parent
    config = dict(force_final_choice=True, name=a.name, label=a.label, lead=a.lead, window=a.window, prompt=a.prompt, shard=a.shard, per_task=a.per_task,
                  questions=str(a.questions), questions_sha256=hashlib.sha256(a.questions.read_bytes()).hexdigest(),
                  prompt_template_sha256=template_sha, model_dir=os.environ["STREAMODA_MODEL_DIR"], weights=os.environ["STREAMODA_WEIGHTS"],
                  weights_sha256=os.environ.get("STREAMODA_WEIGHTS_SHA256"), context="records60", token_budget=22000,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()),
                  source_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in
                                 [Path(__file__).resolve(), Path(ovo_adapter.__file__).resolve(), here / "final_adapter.py", Path(os.environ["STREAMODA_EVAL_PANEL"]),
                                  *sorted((evalroot / "models").glob("*.py"))]})
    metadata = out / "run.jsonl"
    if done:
        if not metadata.is_file():
            raise SystemExit("Cannot verify saved responses. Choose a new output directory.")
        previous = json.loads(metadata.read_text().splitlines()[-1])
        fields = ("force_final_choice", "label", "lead", "window", "prompt", "shard", "per_task",
                  "questions_sha256", "prompt_template_sha256", "weights_sha256", "context", "token_budget")
        if not config["weights_sha256"] or any(previous.get(k) != config[k] for k in fields):
            raise SystemExit("Saved responses use different settings. Choose a new output directory.")
    with metadata.open("a") as f:
        f.write(json.dumps(config) + "\n")
    model = cls(SimpleNamespace(model_path=os.environ["STREAMODA_WEIGHTS"], max_new_tokens=64, temperature=0.0, max_rounds=0,
                                video_max_frames=60, debug_dir=str(out / "debug"), streamo_start_at_query=0))
    with results_path.open("a", buffering=1) as res:
        for k, it in enumerate(items):
            if it["key"] in done: continue
            video = str(a.videos / it["video"])
            options = it["options"]
            if not options[0].startswith("A."):
                options = [f"{letter}. {o}" for letter, o in zip("ABCD", options)]
            plain = [o[2:].strip() for o in options]
            if a.prompt == "sb":
                prompt = template.format(it["question"], *options) + "\n\nThe best option is:"
            else:
                prompt = base._build_br_prompt(it["question"], plain)
            _, _, last_second = base.get_video_meta(video)
            q_time = float(min(seconds(it["time_stamp"]), last_second))
            start = max(0.0, q_time - (a.window - 1))
            ask = max(start, q_time - a.lead)
            trace_name = f"sb_{it['key'].replace(':', '_')}"
            t0 = time.perf_counter(); calls0 = model.calls; error = None; raw = None
            try:
                raw = model.inference(video, prompt, question_second=ask, task="EPM", options=plain,
                                      start_second=start, stop_second=q_time, trace_name=trace_name)
            except Exception as exc:
                error = repr(exc)
            finally:
                for file in frame_cache.glob("*.jpg"): file.unlink()
                model.enc.release_frames()
            response = str(raw).strip() if raw is not None and str(raw).strip() else "?"
            row = dict(key=it["key"], video=it["video"], task_type=it["task_type"], time_stamp=it["time_stamp"], answer=it["answer"],
                       response=response, correct=response[0] == it["answer"], question_time=q_time, video_last_second=last_second,
                       start_second=start, asked_at=ask, model_calls=model.calls - calls0, seconds=round(time.perf_counter() - t0, 2), error=error)
            tr = out / "debug" / f"{trace_name}.json"
            if tr.exists():
                steps = json.loads(tr.read_text()).get("trace", [])
                asked = [s for s in steps if s.get("question_injected")]
                first = next((s for s in asked if s.get("parsed_choice")), None)
                row.update(frames=len(steps), frames_after_question=len(asked), high_after_question=sum(s.get("sense") == "<|sense_hi|>" for s in asked),
                           answered_at=first["ts"] if first else None, forced_final=any(st.get("forced_timeout") for st in steps), answer_text=(first or {}).get("generated"))
            res.write(json.dumps(row) + "\n"); done[it["key"]] = row
            if (k + 1) % 20 == 0 or k + 1 == len(items):
                rows = [done[x["key"]] for x in items if x["key"] in done]
                print(f"[sb] {len(rows)}/{len(items)} answered; correct {sum(r['correct'] for r in rows)}; no answer {sum(r['response'] == '?' for r in rows)}", flush=True)
    rows = [done[x["key"]] for x in items]
    by = collections.defaultdict(list)
    for r in rows: by[r["task_type"]].append(r)
    summary = {t: dict(total=len(v), correct=sum(r["correct"] for r in v), no_answer=sum(r["response"] == "?" for r in v)) for t, v in sorted(by.items())}
    summary["all"] = dict(total=len(rows), correct=sum(r["correct"] for r in rows), no_answer=sum(r["response"] == "?" for r in rows),
                          errors=sum(bool(r["error"]) for r in rows), model_calls=model.calls, kinds=model.kinds, selfchecks=model.selfchecks)
    (out / "SHARD_COMPLETE.json").write_text(json.dumps(summary, indent=1) + "\n")
    for t, s in summary.items(): print(f"[sb] {t}: {s['correct']}/{s['total']} correct, no answer {s['no_answer']}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
