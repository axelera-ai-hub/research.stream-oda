#!/usr/bin/env python3
"""Prints what happened in one output folder of the OVO-Bench run (standard library only, read-only).
usage: smoke_inspect.py <output folder> [max episodes per task]"""
import collections, glob, json, os, statistics, sys

O = sys.argv[1]; per_task = int(sys.argv[2]) if len(sys.argv) > 2 else 2
res = json.load(open(glob.glob(O + "/results/*/*.json")[0]))
if os.path.exists(O + "/EVALUATION_COMPLETE.json"):
    print("complete:", json.dumps(json.load(open(O + "/EVALUATION_COMPLETE.json")))[:600])
shown = collections.Counter()


def show(name, limit=6):
    path = f"{O}/debug/{name}.json"
    if not os.path.exists(path):
        print("     (no trace file", name, ")"); return
    t = json.load(open(path)); steps = t["trace"]
    hi = sum(1 for s in steps if s["sense"] == "<|sense_hi|>")
    answers = [s for s in steps if s.get("text")]
    pre = [s for s in steps if not s["question_injected"]]
    print(f"     trace {name}: start {t.get('start_second')} question {t.get('question_second')} stop {t.get('stop_second')} | "
          f"steps {len(steps)} (before the question {len(pre)}), HIGH tokens {hi}, turns with text {len(answers)}, final {t.get('final_parsed')!r}")
    idx = [i for i, s in enumerate(steps) if s.get("text")][:limit]
    for i in sorted(set([0] + idx + [len(steps) - 1])):
        s = steps[i]; d = s.get("decode_debug", {})
        p = d.get("sense_candidates", {}).get("<|sense_hi|>", {}).get("prob_two_way")
        print(f"        step {i} ts {s['ts']} q={int(s['question_injected'])} {s['generated'][:140]!r} "
              f"parsed={s.get('parsed_choice') or s.get('parsed_yesno') or s.get('parsed_count')} "
              + (f"p_hi={p:.3f} " if p is not None else "") + f"{d.get('kind', 'hard-coded')} in={d.get('input_tokens')} new={d.get('new_tokens')}")


for r in res["realtime"]:
    if shown[r["task"]] >= per_task: continue
    shown[r["task"]] += 1
    print(f"{r['task']} {r['id']}: truth {r['ground_truth']} response {r['response']!r} | {r['question'][:90]}")
    show(f"realtime_{r['task']}_{r['id']}")
for r in res["forward"]:
    if shown[r["task"]] >= per_task: continue
    shown[r["task"]] += 1
    print(f"{r['task']} {r['id']}: " + "; ".join(f"t={x['realtime']} " + (f"type={x['type']} " if 'type' in x else f"count={x.get('count')} " if 'count' in x else "") + f"resp={x.get('response')!r}" for x in r["test_info"][:14]))
    names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{O}/debug/forward_{r['task']}_{r['id']}*.json"))
    for n in names[:2]:
        show(n)
audit = [json.loads(l) for l in open(O + "/context_audit.jsonl")]
if audit:
    w = [x["generate_call_wall_seconds"] for x in audit]
    print(f"model calls {len(audit)}: mean {statistics.mean(w):.3f}s, median {statistics.median(w):.3f}s, max {max(w):.2f}s, total {sum(w):.0f}s; "
          f"input tokens max {max(x['input_tokens'] for x in audit)}; retained frames max {max(x.get('retained_frames', 0) for x in audit)}; "
          f"peak GPU memory {max(x['peak_allocated_gib'] for x in audit):.1f} GiB; kinds {dict(collections.Counter(x['kind'] for x in audit))}")
