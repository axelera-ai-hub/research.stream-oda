"""Independent test of the answer-time labels, "timed" (shares no code with the builder).
usage: python3 -I verify_answer_times.py <base.jsonl> <spans.jsonl> <timed.jsonl> <Streamo-Instruct-465K dir> <audit_code_dir> <accepted_ids.txt> <report.txt>
 1 same frames: every row has the same user turns (time, frame, question text) and the same sensing token on every frame as spans, and the same row fields
 2 same answers: in every second, the answer texts are the same set as in spans (and so as in base); nothing but answers and silence moved
 3 audit contract holds on every row
 4 earliest frame: no answer could sit on an earlier frame of its second: every earlier frame holds another answer, or a question arrives
   between that frame and the answer (or the answer is on the last frame of the row)
 5 against the original annotation (rows that match an entry): the answer is in the second of its original time, on the .0 frame; never
   before its own question; counted separately when it shares a frame with a question
 6 same length: the text of each row has the same characters as in spans (so the trainer token count cannot change)"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[5])
from audit_manifest import analyze
U = re.compile(r"^<(\d+)\.(\d) seconds><\|vision_start\|><\|video_pad\|><\|vision_end\|>(.*)$", re.S); A = re.compile(r"^<\|sense_(hi|lo)\|>( <\|silence\|>| <\|start\|>.*)$", re.S)
ZERO = ("interior_schedule_mismatch", "conflicting_discourse_tags", "silence_with_text", "non_increasing_timestamp", "gap_between_seconds", "off_grid_timestamp", "assistant_sense_count_invalid", "sense_not_prefix", "visual_timestamp_invalid", "assistant_without_timestamp")
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<\|start\|>", "", s or "")).strip().lower()
def read(row):
    ms = row["messages"]; out = []
    for i in range(0, len(ms), 2):
        u, a = U.match(ms[i]["content"]), A.match(ms[i + 1]["content"])
        if not (u and a and ms[i]["role"] == "user" and ms[i + 1]["role"] == "assistant"): raise ValueError("bad turn")
        out.append((int(u.group(1)), int(u.group(2)), u.group(3), a.group(1), a.group(2)))
    return out
def ftime(x):
    try: return float(x)
    except (TypeError, ValueError): return None
orig = defaultdict(list); odir = sys.argv[4]
for sub in os.listdir(odir):
    if sub.startswith(".") or not os.path.isdir(os.path.join(odir, sub)): continue
    for fn in os.listdir(os.path.join(odir, sub)):
        if fn.endswith(".json"):
            for e in json.load(open(os.path.join(odir, sub, fn))): orig[(sub, e.get("video_name"))].append(e)
acc = set(open(sys.argv[6]).read().split("\n")) - {""}
C = defaultdict(Counter); bad = defaultdict(list)
def fail(name, n, msg):
    C["all rows"]["FAIL " + name] += 1
    if len(bad[name]) < 6: bad[name].append(f"line {n}: {msg}")
with open(sys.argv[1], "rb") as f_base, open(sys.argv[2], "rb") as f2, open(sys.argv[3], "rb") as f3:
    for n, (r_base, ra, rb) in enumerate(zip(f_base, f2, f3), 1):
        x, y = json.loads(ra), json.loads(rb); scopes = [C["all rows"]] + ([C["trained rows"]] if f"{x['source']}:{x['sample_id']}" in acc else [])
        for c in scopes: c["rows"] += 1; c["rows identical to spans"] += ra == rb; c["rows identical to base"] += rb == r_base
        try: tx, ty = read(x), read(y)
        except ValueError as e: fail("1 same frames", n, str(e)); continue
        # 1
        if [(s, f, q, k) for s, f, q, k, _ in tx] != [(s, f, q, k) for s, f, q, k, _ in ty] or {k: v for k, v in x.items() if k != "messages"} != {k: v for k, v in y.items() if k != "messages"} or list(x) != list(y): fail("1 same frames", n, f"{x['source']} {x['sample_id']}"); continue
        # 2 and 6
        sx, sy = defaultdict(list), defaultdict(list)
        for s, f, q, k, a in tx: sx[s].append(a)
        for s, f, q, k, a in ty: sy[s].append(a)
        if any(sorted(sx[s]) != sorted(sy[s]) for s in sx): fail("2 same answers", n, f"{x['source']} {x['sample_id']}")
        if sum(len(m["content"]) for m in x["messages"]) != sum(len(m["content"]) for m in y["messages"]) or sorted(m["content"] for m in x["messages"] if m["role"] == "user") != sorted(m["content"] for m in y["messages"] if m["role"] == "user"): fail("6 same length", n, "")
        # 3
        if ra != rb:
            st = analyze(y)
            if any(st[k] for k in ZERO): fail("3 audit contract", n, str({k: st[k] for k in ZERO if st[k]}))
        # 4
        secs = defaultdict(list)
        for i, (s, f, q, k, a) in enumerate(ty): secs[s].append(i)
        Q = [i for i, t in enumerate(ty) if t[2].strip()]; An = [i for i, t in enumerate(ty) if t[4] != " <|silence|>"]
        for c in scopes: c["answers"] += len(An); c["questions"] += len(Q)
        for i in An:
            idx = secs[ty[i][0]]; p = idx.index(i)
            for c in scopes: c[f"answer frame .{ty[i][1]}"] += 1; c["answers on the frame of a question"] += i in Q; c["answers followed by high-rate frames in their second"] += len(idx) - 1 - p > 0; c["high-rate frames after the answer in its second"] += len(idx) - 1 - p
            if p == 0: continue
            for j in idx[:p]:
                if j in An or any(j < q <= i for q in Q): continue
                if i == len(ty) - 1:
                    for c in scopes: c["answers on the last frame of the row (original time after the row)"] += 1
                    break
                fail("4 earliest frame", n, f"{x['source']} {x['sample_id']} answer at {ty[i][0]}.{ty[i][1]} could be on .{ty[j][1]}"); break
            else:
                for c in scopes: c["answers kept off .0 by a question or another answer"] += 1
        # 5
        qt = [clean(ty[i][2]) for i in Q]; at = [clean(ty[i][4]) for i in An]; best = None
        for e in orig.get((x["task_type"].lower(), x.get("video_name")), []):
            eq = e.get("question") or []
            if not eq or not qt or clean(eq[0].get("content")) != qt[0]: continue
            sc = (sum((Counter(clean(r.get("content")) for r in e.get("response", [])) & Counter(at)).values()), -abs(len(e.get("response", [])) - len(at)))
            if best is None or sc > best[0]: best = (sc, e)
        if best is None:
            for c in scopes: c["rows without an original Streamo entry"] += 1
            continue
        e = best[1]; eq, er = e.get("question", []), e.get("response", []); used = set(); last = ty[-1][0] + ty[-1][1] / 10; sameq = [clean(z.get("content")) for z in eq] == qt
        for i, txt in zip(An, at):
            t = ty[i][0] + ty[i][1] / 10; ks = [k for k, r in enumerate(er) if k not in used and clean(r.get("content")) == txt]
            if not ks:
                for c in scopes: c["5 answers whose text is not in the original entry"] += 1
                continue
            rt = lambda r: ftime(r.get("time")) if ftime(r.get("time")) is not None else ftime(r.get("end_time"))
            k = min(ks, key=lambda k: abs(rt(er[k]) - t)); used.add(k); ot = rt(er[k])
            for c in scopes: c["5 answers compared with the original"] += 1
            if ot > last: name = "5 original time after the row: answer on the last frame" if i == len(ty) - 1 else "5 original time after the row: answer not on the last frame"
            elif ty[i][0] != int(ot): name = f"5 answer {'earlier' if ty[i][0] < int(ot) else 'later'} than the original second (as in base)"
            elif ty[i][1] == 0: name = "5 answer on the .0 frame of its original second"
            else: name = "5 answer in its original second but not on .0"
            for c in scopes: c[name] += 1
            if sameq and len(eq) == len(er):
                qi = Q[k]
                for c in scopes: c["5 answer before its own question" if i < qi else "5 answer on its own question's frame" if i == qi else "5 answer after its own question"] += 1
                if i < qi: fail("5 answer before its own question", n, f"{x['source']} {x['sample_id']}")
                if k + 1 < len(Q) and i >= Q[k + 1]:
                    for c in scopes: c["5 answer on the frame of the next question (same time in the original)" if i == Q[k + 1] and ftime(eq[k + 1].get("time")) == ot else "5 answer on or after the next question's frame"] += 1
with open(sys.argv[7], "w") as o:
    def P(s=""): print(s); o.write(s + "\n")
    for scope in ("all rows", "trained rows"):
        P(f"=== {scope} ===")
        for k in sorted(C[scope]): P(f"   {k}: {C[scope][k]}")
    fails = sum(v for k, v in C["all rows"].items() if k.startswith("FAIL")); P(f"failures: {fails}")
    for k, v in bad.items(): P(f" {k}:"); [P("    " + s) for s in v]
    P("VERIFY " + ("PASSED" if not fails else "FAILED"))
