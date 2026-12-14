#!/usr/bin/env python3
"""Merges the shard results of an OVO-Bench run and scores them with the base evaluator's scorer (read-only).
usage: score.py <root> <output dir> <tag prefix, e.g. full> <number of shards> <report.json> [settings...]
For each sensing setting: checks that every episode of scope.json is present exactly once, prints the scorer's
output, the counts behind every accuracy, and what the traces show (empty answers, answer delay, frames used).
"""
import collections, glob, io, json, os, statistics, sys
from contextlib import redirect_stdout
from types import SimpleNamespace

root, outdir, tag, n, report_path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, os.path.join(root, "streamoadaptive2.0/evaluation/ovo_bench"))
from utils.OVOBenchScore import OVOBenchOfflineScore

scope = json.load(open(os.path.join(root, "scope.json")))
expected = collections.Counter((x["task"], x["id"]) for x in scope)
RT, FW = ["STU", "OJR", "ATR", "FPD", "ACR", "OCR"], ["CRR", "SSR", "REC"]
report = {}
for policy in (sys.argv[6:] or ["learned", "always_hi"]):
    merged = {"backward": [], "realtime": [], "forward": []}
    folders, missing = [], []
    for i in range(n):
        for group in ("realtime", "forward"):
            d = os.path.join(outdir, os.environ.get("OVO_PREFIX", "ovo") + f"_{tag}_s{i}of{n}_{policy}_{group}")
            files = glob.glob(d + "/results/*/*.json")
            if len(files) != 1 or not os.path.exists(d + "/EVALUATION_COMPLETE.json"):
                missing.append(os.path.basename(d)); continue
            r = json.load(open(files[0]))
            merged[group] += r[group]; folders.append(d)
    got = collections.Counter((x["task"], x["id"]) for g in ("realtime", "forward") for x in merged[g])
    print(f"================ setting: {policy} ================")
    if missing:
        print(f"NOT COMPLETE: {len(missing)} shard folders unfinished: {missing[:6]}")
    print(f"episodes: {sum(got.values())} of {sum(expected.values())}; each exactly once: {got == expected}")
    scorer = OVOBenchOfflineScore(SimpleNamespace(model=os.environ.get("OVO_MODEL_LABEL", "StreamODA"), mode="offline"), merged)
    buf = io.StringIO()
    with redirect_stdout(buf):
        scorer.score()
    print(buf.getvalue().strip())
    _, rt = scorer.calculate_score_backward_realtime(merged["realtime"])
    _, fw = scorer.calculate_score_forward(merged["forward"])
    counts = {}
    for task in RT:
        v = rt.get(task, []); nulls = sum(1 for x in merged["realtime"] if x["task"] == task and x["response"] is None)
        counts[task] = dict(correct=int(sum(v)), total=len(v), no_answer=nulls)
    for task in FW:
        v = fw.get(task, [])
        nulls = sum(1 for x in merged["forward"] if x["task"] == task for t in x["test_info"] if t.get("response") is None)
        counts[task] = dict(correct=int(sum(v)), total=len(v), no_answer=nulls,
                            episodes=sum(1 for x in merged["forward"] if x["task"] == task))
    for task in RT + FW:
        c = counts[task]
        if c["total"]:
            print(f"   {task}: {c['correct']}/{c['total']} = {100 * c['correct'] / c['total']:.2f}%   without a usable answer: {c['no_answer']}"
                  + (f"   ({c['episodes']} episodes)" if "episodes" in c else ""))
    acc = {t: counts[t]["correct"] / counts[t]["total"] for t in RT + FW if counts[t]["total"]}
    rt_avg = 100 * statistics.mean(acc[t] for t in RT if t in acc) if any(t in acc for t in RT) else None
    fw_avg = 100 * statistics.mean(acc[t] for t in FW if t in acc) if any(t in acc for t in FW) else None
    if rt_avg is None or fw_avg is None:
        print("   nothing to score yet for this setting"); report[policy] = dict(complete=False); continue
    print(f"   real-time average of 6 task accuracies: {rt_avg:.2f}   forward average of 3: {fw_avg:.2f}   mean of the two: {(rt_avg + fw_avg) / 2:.2f}")
    # traces
    delays, at_stop, frames_rt, hi_rt, secs_rt = [], 0, 0, 0, 0.0
    kinds, calls, wall, errors, selfchecks = collections.Counter(), 0, 0.0, 0, 0
    for d in folders:
        done = json.load(open(d + "/EVALUATION_COMPLETE.json"))
        errors += done.get("error_lines") or 0; selfchecks += done.get("encoding_selfchecks_passed") or 0
        for line in open(d + "/context_audit.jsonl"):
            a = json.loads(line); calls += 1; wall += a["generate_call_wall_seconds"]; kinds[a.get("kind")] += 1
        if d.endswith("_realtime"):
            for path in glob.glob(d + "/debug/realtime_*.json"):
                t = json.load(open(path)); steps = t["trace"]
                frames_rt += len(steps); hi_rt += sum(1 for s in steps if s["sense"] == "<|sense_hi|>")
                if steps:
                    secs_rt += steps[-1]["ts"] - steps[0]["ts"] + 1
                first = next((s for s in steps if s.get("parsed_choice")), None)
                if first:
                    delays.append(first["ts"] - float(t["question_second"]))
                    at_stop += first["ts"] >= float(t["stop_second"])
    extra = dict(model_calls=calls, model_call_seconds=round(wall), turn_kinds=dict(kinds), error_lines=errors, encoding_selfchecks_passed=selfchecks)
    if delays:
        q = statistics.quantiles(delays, n=4)
        extra.update(realtime_first_answer_delay_s=dict(median=statistics.median(delays), q1=q[0], q3=q[2], max=max(delays)),
                     realtime_answers_on_last_allowed_frame=int(at_stop), realtime_answered=len(delays),
                     realtime_frames=frames_rt, realtime_high_tokens=hi_rt, realtime_stream_seconds=round(secs_rt))
        print(f"   real-time traces: answered {len(delays)} of {counts and sum(counts[t]['total'] for t in RT)}; first answer after the question: "
              f"median {statistics.median(delays):.1f}s (quartiles {q[0]:.1f}-{q[2]:.1f}, max {max(delays):.1f}); "
              f"on the last allowed frame: {at_stop}; frames shown {frames_rt} over {secs_rt:.0f} stream seconds "
              f"({frames_rt / max(secs_rt, 1):.2f} per second); HIGH tokens {hi_rt}/{frames_rt}")
    print(f"   model calls {calls} ({wall / 60:.1f} GPU-minutes), kinds {dict(kinds)}; 'Error' lines in the logs {errors}; encoding self-checks passed {selfchecks}")
    report[policy] = dict(complete=not missing and got == expected, counts=counts, realtime_avg=rt_avg, forward_avg=fw_avg,
                          scorer_output=buf.getvalue(), **extra)
json.dump(report, open(report_path, "w"), indent=1)
print("report written:", report_path)
