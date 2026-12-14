"""Independent verifier of the answer-frame labels, "framed" (shares no code with the builder; reads the saved file).
usage: python3 -I verify_answer_frames.py <timed.jsonl> <framed.jsonl> <placements.jsonl> <Streamo-Instruct-465K dir> <audit_code_dir> <accepted_ids.txt> <outdir>
A  controls, every row of the output: every user turn carries exactly one timestamped frame and is followed by exactly one assistant
   turn; that turn is exactly one sensing token, one space, one discourse token, then text for start and nothing for silence
B  preservation against timed, row by row: row fields, frame timestamps, questions, the sensing token of every frame, the answer texts
   of every second, the order of the answers in the row, the questions that have arrived when each answer is given; rows that are
   not QA are byte-identical; every difference is a move recorded in placements.jsonl and every recorded move is in the file
C  pairing against the original annotation (rows matching an entry with one response per question): no answer before its own question;
   the count of answers on or after the next question's frame is the same as in timed
D  audit contract on every changed row
Writes verify_report.txt and violations.jsonl; the last line is VERIFY PASSED or VERIFY FAILED."""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[5])
from audit_manifest import analyze
p3, p4, plog, odir, _, pacc, out = sys.argv[1:8]; os.makedirs(out, exist_ok=True)
TOK = re.compile(r"<\|[^|<>]*\|>"); VIS = "<|vision_start|><|video_pad|><|vision_end|>"; STAMP = re.compile(r"<(\d+)\.(\d) seconds>")
UEX = re.compile(r"^<(\d+)\.(\d) seconds>" + re.escape(VIS), re.S)
SENSE = ("<|sense_hi|>", "<|sense_lo|>"); DISC = ("<|silence|>", "<|start|>")
ZERO = ("interior_schedule_mismatch", "conflicting_discourse_tags", "silence_with_text", "non_increasing_timestamp", "gap_between_seconds", "off_grid_timestamp", "assistant_sense_count_invalid", "sense_not_prefix", "visual_timestamp_invalid", "assistant_without_timestamp")
V = Counter(); S = defaultdict(Counter); COMBO = Counter(); vio = open(os.path.join(out, "violations.jsonl"), "w"); shown = Counter()
def flag(kind, n, row, ts, turn):
    V[kind] += 1
    if shown[kind] < 200: shown[kind] += 1; vio.write(json.dumps(dict(type=kind, line=n, row_id=f"{row.get('source')}:{row.get('sample_id')}", task=row.get("task_type"), chunk_index=row.get("chunk_index"), timestamp=ts, turn=turn), ensure_ascii=False) + "\n")
def controls(c):
    """violations of one assistant turn, and (sense, discourse) when it is one of the four valid forms"""
    toks = TOK.findall(c); s = [t for t in toks if t in SENSE]; d = [t for t in toks if t in DISC]; o = [t for t in toks if t not in SENSE and t not in DISC]; bad = []
    if not s and not d: bad.append("no control token")
    elif not s: bad.append("discourse-only (no sensing token)")
    elif not d: bad.append("sense-only (no discourse token)")
    if len(s) > 1: bad.append("duplicated sensing token" if len(set(s)) == 1 else "conflicting sensing tokens")
    if len(d) > 1: bad.append("duplicated discourse token" if len(set(d)) == 1 else "conflicting discourse tokens")
    if o: bad.append("other control token")
    if bad or len(s) != 1 or len(d) != 1: return bad, None
    if c.find(d[0]) < c.find(s[0]): return ["reversed controls (discourse before sensing)"], None
    if not c.startswith(s[0]): return ["text before the sensing token"], None
    rest = c[len(s[0]):]
    if not rest.startswith(" " + d[0]): return ["sensing token not followed by one space and the discourse token"], None
    tail = rest[1 + len(d[0]):]
    if d[0] == "<|start|>":
        if not tail.strip(): return ["START without text"], None
        if not tail.startswith(" ") or tail[1:2].isspace(): return ["START text not separated by exactly one space"], None
    elif tail: return ["SILENCE with text" if tail.strip() else "SILENCE followed by whitespace"], None
    return [], (s[0][8:10], d[0][2:-2])
def read(row):
    """(second, tenth, question text, sensing token, speech) per frame, without any check"""
    ms = row["messages"]; o = []
    for i in range(0, len(ms) - 1, 2):
        u = UEX.match(ms[i]["content"]); a = ms[i + 1]["content"]
        if not u: return None
        o.append((int(u.group(1)), int(u.group(2)), ms[i]["content"][u.end():], a[:12], a[12:]))
    return o
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<\|start\|>", "", s or "")).strip().lower()
def ftime(x):
    try: return float(x)
    except (TypeError, ValueError): return None
orig = defaultdict(list)
for sub in os.listdir(odir):
    if sub.startswith(".") or not os.path.isdir(os.path.join(odir, sub)): continue
    for fn in os.listdir(os.path.join(odir, sub)):
        if fn.endswith(".json"):
            for e in json.load(open(os.path.join(odir, sub, fn))): orig[(sub, e.get("video_name"))].append(e)
acc = set(open(pacc).read().split("\n")) - {""}
moves = defaultdict(dict); LOGN = Counter()
for l in open(plog):
    r = json.loads(l); LOGN["entries"] += 1
    if r["frame_after"] != r["frame_before"]: moves[r["line"]][r["frame_before"]] = r["frame_after"]; LOGN["moves"] += 1
    if round(r["frame_after"] - r["second"], 1) not in r["eligible"]: V["B log: answer frame not among its eligible frames"] += 1
    if not set(r["eligible"]) <= set(r["frames"]): V["B log: eligible frame that is not an observed frame"] += 1
    moves[r["line"]].setdefault("_all", []).append(r)
def pair_stats(x, t):
    """against the original entry: (before own question, on/after next question) counts, or None"""
    Q = [i for i, z in enumerate(t) if z[2].strip()]; An = [i for i, z in enumerate(t) if z[4] != " <|silence|>"]; qt = [clean(t[i][2]) for i in Q]; at = [clean(t[i][4]) for i in An]; best = None
    for e in orig.get((x["task_type"].lower(), x.get("video_name")), []):
        eq = e.get("question") or []
        if not eq or not qt or clean(eq[0].get("content")) != qt[0]: continue
        sc = (sum((Counter(clean(r.get("content")) for r in e.get("response", [])) & Counter(at)).values()), -abs(len(e.get("response", [])) - len(at)))
        if best is None or sc > best[0]: best = (sc, e)
    if best is None: return None
    e = best[1]; eq, er = e.get("question", []), e.get("response", []); used = set()
    if [clean(z.get("content")) for z in eq] != qt or len(eq) != len(er): return None
    rt = lambda r: ftime(r.get("time")) if ftime(r.get("time")) is not None else ftime(r.get("end_time")); before = nxt = same = n = 0
    for i, txt in zip(An, at):
        tt = t[i][0] + t[i][1] / 10; ks = [k for k, r in enumerate(er) if k not in used and clean(r.get("content")) == txt and rt(r) is not None]
        if not ks: continue
        k = min(ks, key=lambda k: abs(rt(er[k]) - tt)); used.add(k); n += 1; before += i < Q[k]; same += i == Q[k]; nxt += k + 1 < len(Q) and i >= Q[k + 1]
    return n, before, same, nxt
n3 = n4 = 0
with open(p3, "rb") as f3, open(p4, "rb") as f4:
    for n, rb in enumerate(f4, 1):
        ra = f3.readline(); n4 += 1; n3 += bool(ra)
        if not ra: V["B output has more rows than timed"] += 1; break
        y = json.loads(rb); qa = y.get("task_type") == "QA"; trained = f"{y.get('source')}:{y.get('sample_id')}" in acc
        scopes = [S["all rows"]] + ([S["QA rows"]] if qa else [S["rows that are not QA"]]) + ([S["trained rows"]] if trained else []) + ([S["trained QA rows"]] if trained and qa else [])
        for c in scopes: c["rows"] += 1; c["rows identical to timed"] += ra == rb
        # A: controls, straight from the saved messages
        ms = y.get("messages", []); pend = None; prev = -1.0
        for i, m in enumerate(ms):
            c = m.get("content", "")
            if m.get("role") == "user":
                if pend is not None: flag("missing assistant turn", n, y, pend[0], pend[1][:300])
                st = STAMP.findall(c); nv = c.count(VIS)
                for cc in scopes: cc["timestamped visual turns"] += 1
                ts = float(f"{st[0][0]}.{st[0][1]}") if st else None
                if len(st) != 1 or nv != 1 or not UEX.match(c): flag("user turn without exactly one timestamped frame at its start", n, y, ts, c[:300])
                elif ts <= prev: flag("non-increasing timestamp", n, y, ts, c[:300])
                elif st[0][1] not in "037": flag("timestamp off the .0/.3/.7 grid", n, y, ts, c[:300])
                if TOK.findall(c.replace(VIS, "")): flag("control token inside a user turn", n, y, ts, c[:300])
                if ts is not None: prev = ts
                pend = (ts, c)
            elif m.get("role") == "assistant":
                if pend is None: flag("assistant turn without a timestamped visual turn (extra or duplicated)", n, y, None, c[:300]); continue
                bad, combo = controls(c); ts = pend[0]; pend = None
                for b in bad: flag(b, n, y, ts, c[:300])
                if combo:
                    slot = "." + str(int(round((ts % 1) * 10))) if ts is not None else "?"
                    for cc in scopes: cc[f"{combo[0]} + {combo[1]}"] += 1; cc["valid control pairs"] += 1
                    COMBO[("QA" if qa else "not QA", trained, combo, slot)] += 1
            else: flag("turn with another role", n, y, None, c[:300])
        if pend is not None: flag("missing assistant turn", n, y, pend[0], pend[1][:300])
        # B: preservation
        x = json.loads(ra)
        if not qa and ra != rb: flag("B row that is not QA differs from timed", n, y, None, "")
        if ra == rb: 
            if n in moves and any(k != "_all" for k in moves[n]): flag("B recorded move missing from the file", n, y, None, "")
            continue
        for c in scopes: c["rows changed"] += 1
        if list(x) != list(y) or {k: v for k, v in x.items() if k != "messages"} != {k: v for k, v in y.items() if k != "messages"}: flag("B row fields differ", n, y, None, "")
        tx, ty = read(x), read(y)
        if tx is None or ty is None or len(x["messages"]) != len(y["messages"]): flag("B frames differ", n, y, None, ""); continue
        if [m["content"] for m in x["messages"][0::2]] != [m["content"] for m in y["messages"][0::2]]: flag("B user turns differ (timestamps or questions)", n, y, None, "")
        if [z[3] for z in tx] != [z[3] for z in ty]: flag("B sensing token differs on a frame", n, y, None, "")
        sx, sy = defaultdict(list), defaultdict(list)
        for z in tx: sx[z[0]].append(z[4])
        for z in ty: sy[z[0]].append(z[4])
        if any(sorted(sx[s]) != sorted(sy[s]) for s in sx): flag("B answer texts of a second differ", n, y, None, "")
        ax = [i for i, z in enumerate(tx) if z[4] != " <|silence|>"]; ay = [i for i, z in enumerate(ty) if z[4] != " <|silence|>"]
        if [tx[i][4] for i in ax] != [ty[i][4] for i in ay]: flag("B order of the answers differs", n, y, None, "")
        else:
            qn = lambda t, i: sum(1 for z in t[:i + 1] if z[2].strip())
            if any(qn(tx, i) != qn(ty, j) for i, j in zip(ax, ay)): flag("B an answer crossed the arrival of a question", n, y, None, "")
            if any(qn(ty, j) == 0 for i, j in zip(ax, ay) if qn(tx, i) > 0): flag("B answer before any question", n, y, None, "")
            for c in scopes: c["answers moved"] += sum(i != j for i, j in zip(ax, ay)); c["answers moved later"] += sum(i < j for i, j in zip(ax, ay)); c["answers moved earlier"] += sum(i > j for i, j in zip(ax, ay))
            mv = {round(tx[i][0] + tx[i][1] / 10, 1): round(ty[j][0] + ty[j][1] / 10, 1) for i, j in zip(ax, ay) if i != j}; lg = {k: v for k, v in moves.get(n, {}).items() if k != "_all"}
            if mv != lg: flag("B moves in the file do not match placements.jsonl", n, y, None, json.dumps([sorted(mv.items())[:3], sorted(lg.items())[:3]]))
        st = analyze(y)
        if any(st[k] for k in ZERO): flag("D audit contract", n, y, None, str({k: st[k] for k in ZERO if st[k]}))
        # C: pairing against the original annotation
        a, b = pair_stats(x, tx), pair_stats(y, ty)
        if a and b:
            for c in scopes: c["C answers compared with their original question"] += b[0]; c["C answers on their own question's frame"] += b[2]; c["C answers on their own question's frame in timed"] += a[2]; c["C answers on or after the next question's frame"] += b[3]; c["C answers on or after the next question's frame in timed"] += a[3]
            if b[1]: flag("C answer before its own question", n, y, None, "")
            if a[3] != b[3] or a[0] != b[0]: flag("C pairing against the original changed", n, y, None, str((a, b)))
        if n % 50000 == 0: print(n, flush=True)
    if f3.readline(): V["B output has fewer rows than timed"] += 1
qa_log = sum(len(v.get("_all", [])) for v in moves.values())
with open(os.path.join(out, "verify_report.txt"), "w") as o:
    def P(s=""): print(s); o.write(s + "\n")
    P(f"rows read: timed {n3}, framed {n4}; placements.jsonl entries {LOGN['entries']}, recorded moves {LOGN['moves']}")
    for scope in ("all rows", "QA rows", "rows that are not QA", "trained rows", "trained QA rows"):
        P(f"=== {scope} ===")
        for k in sorted(S[scope]): P(f"   {k}: {S[scope][k]}")
    P(); P("control pairs by frame slot (valid turns only)")
    P("%-10s %-8s %-18s %12s %12s %12s" % ("rows", "trained", "pair", ".0", ".3", ".7"))
    for grp in ("QA", "not QA"):
        for tr in (True, False, None):
            for combo in (("hi", "silence"), ("hi", "start"), ("lo", "silence"), ("lo", "start")):
                v = [sum(c for (g, t, cb, s), c in COMBO.items() if g == grp and cb == combo and s == sl and (tr is None or t == tr)) for sl in (".0", ".3", ".7")]
                P("%-10s %-8s %-18s %12d %12d %12d" % (grp, {True: "yes", False: "no", None: "all"}[tr], f"sense_{combo[0]} + {combo[1]}", *v))
    P(); P(f"timestamps checked: {S['all rows']['timestamped visual turns']}; turns with a valid control pair: {S['all rows']['valid control pairs']}")
    P("violations by type: " + ("none" if not V else ""))
    for k in sorted(V): P(f"   {k}: {V[k]}")
    P("VERIFY " + ("PASSED" if not V and n3 == n4 and S['all rows']['timestamped visual turns'] == S['all rows']['valid control pairs'] else "FAILED"))
