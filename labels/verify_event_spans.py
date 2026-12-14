"""Independent check of every label in the event-span labels, "spans" (does not import the builder).
usage: python3 -I verify_event_spans.py <base.jsonl> <spans.jsonl> <event_spans.jsonl> <recovered_spans.jsonl> <shortened_rows.jsonl> <report.txt> [exclude_rows.txt]
A second is "high-rate" when it has frames at .0/.3/.7. Tests:
 1 structure: user/assistant pairs, one frame per user turn, rising timestamps on the .0/.3/.7 grid, no missing second, every interior second has 1 or 3 frames
 2 token rule: in every second except the last two, all tokens say hi exactly when the next second is high-rate
 3 content: the questions and answers (time and text) are the same as in base, and every base frame is still present
 4 spans applied: for every answer, each second from its event start (after the question second) to the answer is high-rate, unless the row was shortened
 5 nothing extra: every high-rate second is high-rate in base or inside one of those spans
 6 anticipation: the second before each new high-rate second carries hi tokens (follows from 2, counted separately)"""
import json, re, sys
from collections import Counter, defaultdict
U = re.compile(r"^<(\d+)\.(\d) seconds><\|vision_start\|><\|video_pad\|><\|vision_end\|>(.*)$", re.S); A = re.compile(r"^<\|sense_(hi|lo)\|>( <\|silence\|>| <\|start\|>.*)$", re.S)
INT_T = {"event_grounding", "action_caption", "event_caption"}; INT_Q = {"llava_video", "ego_timeqa"}
def read(row):
    ms = row["messages"]; out = []; assert len(ms) % 2 == 0
    for i in range(0, len(ms), 2):
        u, a = U.match(ms[i]["content"]), A.match(ms[i + 1]["content"]); assert ms[i]["role"] == "user" and ms[i + 1]["role"] == "assistant" and u and a, "bad turn"
        out.append((int(u.group(1)), int(u.group(2)), u.group(3), a.group(1), a.group(2)))
    return out
spans = {}; rec = {}; short = {}
for l in open(sys.argv[3]): r = json.loads(l); spans[r["key"]] = r["start"]
for l in open(sys.argv[4]):
    r = json.loads(l)
    if r.get("spans"): rec[(r["key"], str(r["sample_id"]))] = r["spans"]
for l in open(sys.argv[5]): r = json.loads(l); short[r["line"]] = r["cap"]
report = sys.argv[6]; excl = set(open(sys.argv[7]).read().split("\n")) if len(sys.argv) > 7 else set()
C = Counter(); bad = defaultdict(list)
def fail(name, n, msg):
    C["FAIL " + name] += 1
    if len(bad[name]) < 5: bad[name].append(f"line {n}: {msg}")
with open(sys.argv[1], "rb") as fa, open(sys.argv[2], "rb") as fb:
    for n, (ra, rb) in enumerate(zip(fa, fb), 1):
        x, y = json.loads(ra), json.loads(rb); C["rows"] += 1
        try: tx, ty = read(x), read(y)
        except AssertionError as e: fail("1 structure", n, str(e)); continue
        # 1 structure
        times = [s * 10 + f for s, f, _, _, _ in ty]; secs = defaultdict(list)
        for s, f, _, tok, _ in ty: secs[s].append((f, tok))
        order = sorted(secs); ok = all(b > a for a, b in zip(times, times[1:])) and all(f in (0, 3, 7) for _, f, _, _, _ in ty) and order == list(range(order[0], order[-1] + 1)) and all([f for f, _ in secs[s]] in ([0], [0, 3, 7]) for s in order[1:-1]) and len(ty) <= 256
        if not ok: fail("1 structure", n, f"{x['source']} {x['sample_id']}")
        C["frames"] += len(ty); hi = {s for s in order if len(secs[s]) >= 2}; oldsecs = defaultdict(int)
        for s, _, _, _, _ in tx: oldsecs[s] += 1
        hi_base = {s for s in oldsecs if oldsecs[s] >= 2}
        # 2 token rule
        for k, s in enumerate(order[:-2]):
            want = "hi" if len(secs[order[k + 1]]) == 3 else "lo"; C["2 seconds tested"] += 1
            if any(tok != want for _, tok in secs[s]): fail("2 token rule", n, f"second {s} tokens {[t for _, t in secs[s]]} next has {len(secs[order[k + 1]])} frames")
        # 3 content
        if [(s, f, q, a) for s, f, q, _, a in tx] != [(s, f, q, a) for s, f, q, _, a in ty if (q or a != " <|silence|>" or (s, f) in {(s2, f2) for s2, f2, _, _, _ in tx})]: fail("3 content", n, f"{x['source']} {x['sample_id']}")
        if any(q or a != " <|silence|>" for s, f, q, _, a in ty if (s, f) not in {(s2, f2) for s2, f2, _, _, _ in tx}): fail("3 content", n, "an added frame carries text")
        if {k: v for k, v in x.items() if k != "messages"} != {k: v for k, v in y.items() if k != "messages"}: fail("3 content", n, "row fields differ")
        # 4 and 5: expected spans, written from the policy text
        task, src, sid = x["task_type"], x["source"], str(x["sample_id"]); key = f"{task} / {src}"; interval = task.lower() in INT_T or (task.lower() == "qa" and src.lower() in INT_Q)
        orig = rec.get((key, sid)); cap = short.get(n); expect = set(); q_at = prev = None
        for s, f, q, _, a in tx:
            t = s + f / 10
            if q.strip(): q_at, prev = t, None
            if a == " <|silence|>" or not re.sub(r"<\|start\|>", "", a).strip(): continue
            if q_at is None: continue
            before = prev if prev is not None else q_at; prev = t; start = None
            if orig:
                cand = [sp for sp in orig if sp[0] <= t and q_at <= sp[1]]
                if cand: start = max(cand, key=lambda sp: sp[0])[0]; C["answers with an original span"] += 1
            if start is None and not interval:
                k = f"{key}|{sid}|{x.get('chunk_index', 0)}|{t}"
                if k in spans and f"{key}|{sid}|{x.get('chunk_index', 0)}" not in excl: start = spans[k]; C["answers with a TimeLens2 span"] += 1
                else: start = max(before, t - 5); C["answers with the fixed rule"] += 1
            if start is None: C["answers left as in base"] += 1; continue
            first = max(int(start + 1e-6), int(q_at + 1e-6) + 1)
            if cap == "base": continue
            if cap is not None: first = max(first, int(t - cap + 1e-6))
            need = set(range(first, s + 1)); expect |= need; C["4 span seconds expected"] += len(need)
            miss = [z for z in need if z not in hi and not (z == order[-1] and len(secs[z]) == 1)]
            if miss: fail("4 spans applied", n, f"{key} {sid} answer at {t}: seconds {miss[:6]} not high-rate")
        extra = hi - hi_base - expect
        if extra: fail("5 nothing extra", n, f"{key} {sid}: unexplained high-rate seconds {sorted(extra)[:6]}")
        if hi_base - hi: fail("5 nothing extra", n, f"{key} {sid}: base high-rate seconds lost {sorted(hi_base - hi)[:6]}")
        for z in hi - hi_base:
            if z - 1 in secs and z - 1 != order[-2] and z != order[0]:
                C["6 new high seconds tested"] += 1
                if any(tok != "hi" for _, tok in secs[z - 1]): fail("6 anticipation", n, f"second {z - 1} before new high second {z}")
        C["new high-rate seconds"] += len(hi - hi_base); C["rows with every second high-rate"] += len(hi) == len(order); C["rows with every second high-rate in base"] += len(hi_base) == len(oldsecs)
        if n % 50000 == 0: print(n, flush=True)
with open(sys.argv[6], "w") as o:
    for s in [f"{k}: {v}" for k, v in sorted(C.items())] + [f"  example {k}: {m}" for k in bad for m in bad[k]] + ["VERIFY " + ("PASSED" if not bad else "FAILED")]: print(s); o.write(s + "\n")
