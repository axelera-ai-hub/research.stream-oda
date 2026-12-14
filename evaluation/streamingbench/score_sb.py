#!/usr/bin/env python3
"""Merges the shards of one StreamingBench run and prints the scores (standard library only, read-only).
usage: score_sb.py <questions_real.json> <output dir> <run name prefix> <number of shards> <report.json>
Scoring is the benchmark's (count.py): an answer counts when its first character equals the answer letter; a
question without an answer ("?") is wrong. Every question of the file must be present exactly once."""
import collections, json, os, sys

questions, outdir, prefix, n, report_path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
SHORT = {"Object Recognition": "OP", "Causal Reasoning": "CR", "Clips Summarize": "CS", "Attribute Recognition": "ATP",
         "Event Understanding": "EU", "Text-Rich Understanding": "TR", "Prospective Reasoning": "PR",
         "Spatial Understanding": "SU", "Action Recognition": "ACP", "Counting": "CT"}
expected = collections.Counter(f"{vi}:{qi}" for vi, e in enumerate(json.load(open(questions))) for qi, _ in enumerate(e["questions"]))
rows, incomplete = {}, []
for i in range(n):
    d = f"{outdir}/{prefix}_s{i}of{n}"
    if not os.path.exists(d + "/SHARD_COMPLETE.json"): incomplete.append(os.path.basename(d))
    if os.path.exists(d + "/results.jsonl"):
        for line in open(d + "/results.jsonl"):
            r = json.loads(line)
            if r["key"] in rows: raise SystemExit(f"question {r['key']} answered twice")
            rows[r["key"]] = r
got = collections.Counter(rows.keys())
subset = any("per_task" in l and json.loads(l).get("per_task") for i in range(n) if os.path.exists(f"{outdir}/{prefix}_s{i}of{n}/run.jsonl")
             for l in open(f"{outdir}/{prefix}_s{i}of{n}/run.jsonl"))
print(f"================ {prefix} ================")
if incomplete: print(f"NOT COMPLETE: shards unfinished: {incomplete}")
print(f"questions: {len(rows)} of {sum(expected.values())}; every question exactly once: {got == expected}" + ("  (a per-task subset was requested)" if subset else ""))
by = collections.defaultdict(list)
for r in rows.values(): by[r["task_type"]].append(r)
report = {"tasks": {}, "complete": not incomplete and (got == expected or subset)}
accs = []
for t in SHORT:
    v = by.get(t, [])
    if not v: continue
    c = sum(r["correct"] for r in v); na = sum(r["response"] == "?" for r in v); accs.append(100 * c / len(v))
    report["tasks"][SHORT[t]] = dict(task=t, correct=c, total=len(v), no_answer=na, accuracy=round(100 * c / len(v), 2))
    print(f"   {SHORT[t]:4} {t:26} {c:4}/{len(v):4} = {100 * c / len(v):6.2f}%   without an answer: {na}")
allr = list(rows.values())
if allr:
    c = sum(r["correct"] for r in allr); na = sum(r["response"] == "?" for r in allr); ans = [r for r in allr if r["response"] != "?"]
    waits = sorted(r["answered_at"] - r["asked_at"] for r in ans if r.get("answered_at") is not None)
    report["all"] = dict(correct=c, total=len(allr), no_answer=na, accuracy=round(100 * c / len(allr), 2), mean_of_task_accuracies=round(sum(accs) / len(accs), 2),
                         accuracy_when_answered=round(100 * sum(r["correct"] for r in ans) / max(1, len(ans)), 2), errors=sum(bool(r["error"]) for r in allr),
                         model_calls=sum(r["model_calls"] for r in allr), frames=sum(r.get("frames", 0) for r in allr),
                         frames_after_question=sum(r.get("frames_after_question", 0) for r in allr), high_after_question=sum(r.get("high_after_question", 0) for r in allr),
                         median_wait_seconds=waits[len(waits) // 2] if waits else None)
    a = report["all"]
    print(f"   all questions: {c}/{len(allr)} = {a['accuracy']:.2f}%   mean of the task accuracies: {a['mean_of_task_accuracies']:.2f}%   without an answer: {na}"
          f"   accuracy when it answered: {a['accuracy_when_answered']:.2f}%")
    print(f"   model calls {a['model_calls']}; frames shown {a['frames']} ({a['frames_after_question']} after the question, {a['high_after_question']} of them with the HIGH token);"
          f" median wait from question to answer {a['median_wait_seconds']} s; questions with an error {a['errors']}")
json.dump(report, open(report_path, "w"), indent=1)
print("report written:", report_path)
if not report["complete"] or not allr:
    raise SystemExit("Incomplete StreamingBench evaluation")
