"""Independent verifier of the final labels, "final" (shares no code with extend_high_after_answer.py or build_event_spans.py; reads the saved files).
usage: python3 -I verify_high_after_answer.py <framed.jsonl> <final.jsonl> <extensions.jsonl> <recovered_spans.jsonl> <accepted_ids> <audit_code_dir> <outdir>
A  controls on every turn of every row: one timestamped frame per user turn, one assistant turn after it, exactly one sensing token,
   one space, one discourse token, text after start and nothing after silence
B  against framed, row by row: rows not listed in extensions.jsonl are byte-identical; in changed rows the row fields are identical, the
   framed frames (user turn and speech) are an ordered subsequence of the final frames, questions and answers keep timestamp and text,
   every inserted frame is a silent .3/.7 frame without question text, in a second that had one frame, inside a recovered span after an answer
C  schedule and sensing together: interior seconds have 1 or 3 frames; in every second except the last two of a row all sensing tokens
   say hi exactly when the next second has 3 frames; for each answer with a span running on, the frames actually present in T+1 and the
   token on the last frame of T are recorded, and every disagreement is listed (exceptions.jsonl)
D  audit contract and the 256-frame limit on every changed row
Writes verify_report.txt, violations.jsonl, exceptions.jsonl, extended_answers.jsonl; last line VERIFY PASSED or VERIFY FAILED."""
import json, math, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[6])
from audit_manifest import analyze
p4, p5, plog, prec, pacc, _, out = sys.argv[1:8]; os.makedirs(out, exist_ok=True)
TOK = re.compile(r"<\|[^|<>]*\|>"); VIS = "<|vision_start|><|video_pad|><|vision_end|>"; STAMP = re.compile(r"<(\d+)\.(\d) seconds>")
UEX = re.compile(r"^<(\d+)\.(\d) seconds>" + re.escape(VIS), re.S)
SENSE = ("<|sense_hi|>", "<|sense_lo|>"); DISC = ("<|silence|>", "<|start|>")
ZERO = ("interior_schedule_mismatch", "conflicting_discourse_tags", "silence_with_text", "non_increasing_timestamp", "gap_between_seconds", "off_grid_timestamp", "assistant_sense_count_invalid", "sense_not_prefix", "visual_timestamp_invalid", "assistant_without_timestamp")
V = Counter(); S = defaultdict(Counter); shown = Counter(); vio = open(os.path.join(out, "violations.jsonl"), "w"); exc = open(os.path.join(out, "exceptions.jsonl"), "w"); ext = open(os.path.join(out, "extended_answers.jsonl"), "w")
def flag(kind, n, row, ts=None, turn=""):
    V[kind] += 1
    if shown[kind] < 100: shown[kind] += 1; vio.write(json.dumps(dict(type=kind, line=n, row_id=f"{row.get('source')}:{row.get('sample_id')}", task=row.get("task_type"), timestamp=ts, turn=turn), ensure_ascii=False) + "\n")
def controls(c):
    toks = TOK.findall(c); s = [t for t in toks if t in SENSE]; d = [t for t in toks if t in DISC]; o = [t for t in toks if t not in SENSE and t not in DISC]; bad = []
    if not s and not d: bad.append("A no control token")
    elif not s: bad.append("A discourse-only (no sensing token)")
    elif not d: bad.append("A sense-only (no discourse token)")
    if len(s) > 1: bad.append("A duplicated sensing token" if len(set(s)) == 1 else "A conflicting sensing tokens")
    if len(d) > 1: bad.append("A duplicated discourse token" if len(set(d)) == 1 else "A conflicting discourse tokens")
    if o: bad.append("A other control token")
    if bad: return bad
    if c.find(d[0]) < c.find(s[0]): return ["A reversed controls"]
    if not c.startswith(s[0]) or not c[len(s[0]):].startswith(" " + d[0]): return ["A controls not at the start in the form sense, space, discourse"]
    tail = c[len(s[0]) + 1 + len(d[0]):]
    if d[0] == "<|start|>":
        if not tail.strip(): return ["A START without text"]
        if not tail.startswith(" ") or tail[1:2].isspace(): return ["A START text not separated by exactly one space"]
    elif tail: return ["A SILENCE with text or trailing characters"]
    return []
def frames(row):
    ms = row["messages"]; o = []
    if len(ms) % 2: return None
    for i in range(0, len(ms), 2):
        u = UEX.match(ms[i]["content"]); a = ms[i + 1]["content"]
        if not u or ms[i]["role"] != "user" or ms[i + 1]["role"] != "assistant" or a[:12] not in SENSE: return None
        o.append(dict(sec=int(u.group(1)), d=int(u.group(2)), q=ms[i]["content"][u.end():], u=ms[i]["content"], sense=a[8:10], speech=a[12:]))
    return o
acc = set(open(pacc).read().split("\n")) - {""}; rec = {}
for l in open(prec):
    r = json.loads(l)
    if r.get("spans"): rec[(r["key"], str(r["sample_id"]))] = r["spans"]
logged = defaultdict(list)
for l in open(plog): r = json.loads(l); logged[r["line"]].append(r)
n4 = n5 = 0
with open(p4, "rb") as f4, open(p5, "rb") as f5:
    for n, rb in enumerate(f5, 1):
        ra = f4.readline(); n5 += 1; n4 += bool(ra)
        if not ra: V["B output has more rows than framed"] += 1; break
        y = json.loads(rb); key = f"{y.get('task_type')} / {y.get('source')}"; sid = str(y.get("sample_id")); tr = f"{y.get('source')}:{sid}" in acc
        sc = [S["all rows"], S["trained rows" if tr else "rows not trained"]]
        for c in sc: c["rows"] += 1
        # A
        pend = None; prev = -1.0
        for m in y.get("messages", []):
            c = m.get("content", "")
            if m.get("role") == "user":
                if pend is not None: flag("A missing assistant turn", n, y, pend, c[:200])
                st = STAMP.findall(c); ts = float(f"{st[0][0]}.{st[0][1]}") if st else None
                for cc in sc: cc["timestamped visual turns"] += 1
                if len(st) != 1 or c.count(VIS) != 1 or not UEX.match(c): flag("A user turn without exactly one timestamped frame at its start", n, y, ts, c[:200])
                elif ts <= prev: flag("A non-increasing timestamp", n, y, ts, c[:200])
                elif st[0][1] not in "037": flag("A timestamp off the .0/.3/.7 grid", n, y, ts, c[:200])
                if TOK.findall(c.replace(VIS, "")): flag("A control token inside a user turn", n, y, ts, c[:200])
                prev = ts if ts is not None else prev; pend = ts if ts is not None else -1
            elif m.get("role") == "assistant":
                if pend is None: flag("A assistant turn without a visual turn (extra or duplicated)", n, y, None, c[:200]); continue
                bad = controls(c)
                for b in bad: flag(b, n, y, pend, c[:200])
                if not bad:
                    for cc in sc: cc["turns with a valid control pair"] += 1
                pend = None
            else: flag("A turn with another role", n, y)
        if pend is not None: flag("A missing assistant turn", n, y, pend)
        # B
        if ra == rb:
            for c in sc: c["rows identical to framed"] += 1
            if any(e["frames_after"] != e["frames_before"] for e in logged.get(n, [])): flag("B row logged as extended is identical to framed", n, y)
            continue
        for c in sc: c["rows changed"] += 1; c[f"rows changed: {key}"] += 1
        if n not in logged: flag("B changed row is not in extensions.jsonl", n, y)
        x = json.loads(ra)
        if list(x) != list(y) or {k: v for k, v in x.items() if k != "messages"} != {k: v for k, v in y.items() if k != "messages"}: flag("B row fields differ", n, y)
        fx, fy = frames(x), frames(y)
        if fx is None or fy is None: flag("B row cannot be read as frames", n, y); continue
        p = 0; ins = []
        for j, t in enumerate(fy):
            if p < len(fx) and t["u"] == fx[p]["u"] and t["speech"] == fx[p]["speech"]: t["old"] = p; p += 1
            else: t["old"] = None; ins.append(j)
        if p != len(fx): flag("B framed frames are not an ordered subsequence of the final frames", n, y, None, f"matched {p} of {len(fx)}"); continue
        if len(fy) != len(fx) + len(ins): flag("B frame count", n, y)
        if any(e["frames_before"] != len(fx) or e["frames_after"] != len(fy) for e in logged.get(n, [])): flag("B frame counts differ from extensions.jsonl", n, y)
        if [(t["sec"], t["d"], t["q"]) for t in fx if t["q"].strip()] != [(t["sec"], t["d"], t["q"]) for t in fy if t["q"].strip()]: flag("B questions differ (time or text)", n, y)
        ax = [(t["sec"], t["d"], t["speech"]) for t in fx if t["speech"] != " <|silence|>"]; ay = [(t["sec"], t["d"], t["speech"]) for t in fy if t["speech"] != " <|silence|>"]
        if ax != ay: flag("B answers differ (time or text)", n, y)
        cx = Counter(t["sec"] for t in fx); cy = Counter(t["sec"] for t in fy); secs = sorted(cy); last = secs[-1]
        allowed = set(); spans = rec.get((key, sid), [])
        for (T, d, _) in ay:
            for s, e in spans:
                if s - 1 <= T + d / 10 and math.ceil(e) - 1 >= T + 1: allowed.update(range(T + 1, min(math.ceil(e) - 1, last) + 1))
        for j in ins:
            t = fy[j]
            if t["speech"] != " <|silence|>": flag("B inserted frame is not silent", n, y, t["sec"] + t["d"] / 10, t["speech"][:100])
            if t["q"] != "": flag("B inserted frame carries text in its user turn", n, y, t["sec"] + t["d"] / 10, t["q"][:100])
            if t["d"] not in (3, 7): flag("B inserted frame is not a .3/.7 frame", n, y, t["sec"] + t["d"] / 10)
            if cx[t["sec"]] != 1: flag("B frame inserted in a second that did not have exactly one frame", n, y, t["sec"] + t["d"] / 10)
            if t["sec"] not in allowed: flag("B frame inserted outside a recovered span after an answer", n, y, t["sec"] + t["d"] / 10)
        for c in sc: c["frames added"] += len(ins); c[f"frames added: {key}"] += len(ins); c["seconds made high-rate"] += len({fy[j]["sec"] for j in ins})
        # C
        bysec = defaultdict(list)
        for t in fy: bysec[t["sec"]].append(t)
        if secs != list(range(secs[0], last + 1)): flag("C gap between seconds", n, y)
        for s in secs[1:-1]:
            if [t["d"] for t in bysec[s]] not in ([0], [0, 3, 7]): flag("C interior second without 1 or 3 frames", n, y, s)
        for k, s in enumerate(secs[:-2]):
            want = "hi" if cy[secs[k + 1]] == 3 else "lo"
            if any(t["sense"] != want for t in bysec[s]): flag("C sensing token does not match the frames of the next second", n, y, s, str([t["sense"] for t in bysec[s]]) + f" next second has {cy[secs[k + 1]]} frames")
        for t in fy:
            if t["old"] is not None and t["sense"] != fx[t["old"]]["sense"]:
                for c in sc: c["sensing tokens changed on original frames"] += 1; c["... of which in the last two seconds of the row"] += t["sec"] >= last - 1
                if not (t["sense"] == "hi" and fx[t["old"]]["sense"] == "lo"): flag("C an original sensing token changed from hi to lo", n, y, t["sec"] + t["d"] / 10)
        for (T, d, sp) in ay:
            rng = set()
            for s, e in spans:
                if s - 1 <= T + d / 10 and math.ceil(e) - 1 >= T + 1: rng.update(range(T + 1, min(math.ceil(e) - 1, last) + 1))
            if not rng: continue
            b4 = cx.get(T + 1, 0); b5 = cy.get(T + 1, 0); lastf = bysec[T][-1]; newhi = sum(1 for s in rng if cx[s] == 1 and cy[s] == 3); stay = sum(1 for s in rng if cy[s] != 3)
            name = "T+1 LOW -> HIGH" if (b4, b5) == (1, 3) else "T+1 already HIGH in framed" if (b4, b5) == (3, 3) else "T+1 still LOW" if (b4, b5) == (1, 1) else "no T+1 in the row" if b5 == 0 else f"T+1 {b4} -> {b5} frames"
            for c in sc:
                c["answers with a span running past their second"] += 1; c[f"{key} | answers with a span running past their second"] += 1; c[f"{key} | {name}"] += 1
                c[f"{key} | answers with at least one new high-rate second after them"] += newhi > 0; c[f"{key} | wanted seconds that stayed low-rate (limit or row end)"] += stay
                c[f"{key} | last frame of T says {lastf['sense']}, T+1 has {b5} frame(s)"] += 1
            okpair = (lastf["sense"] == "hi") == (b5 == 3) or b5 == 0
            rowinfo = dict(line=n, key=key, sample_id=sid, trained=tr, answer=round(T + d / 10, 1), answer_slot=d, tokens_T=[t["sense"] for t in bysec[T]], frames_T1_framed=b4, frames_T1_final=b5, new_high_seconds=newhi, wanted_until=max(rng), seconds_left_in_row=last - T, change=name)
            ext.write(json.dumps(rowinfo) + "\n")
            if not okpair or (newhi == 0) or lastf["sense"] != "hi":
                why = "token on the last frame of T disagrees with the frames of T+1" if not okpair else "no new high-rate second after this answer" if newhi == 0 else "last frame of T does not say hi"
                exc.write(json.dumps(dict(rowinfo, why=why)) + "\n")
                for c in sc: c[f"exception: {why}"] += 1
            if not okpair: flag("C last frame of the answer second disagrees with the frames observed in T+1", n, y, T, str(rowinfo))
        # D
        if len(fy) > 256: flag("D more than 256 frames", n, y)
        st = analyze(y)
        if any(st[k] for k in ZERO): flag("D audit contract", n, y, None, str({k: st[k] for k in ZERO if st[k]}))
        if n % 50000 == 0: print(n, flush=True)
    if f4.readline(): V["B output has fewer rows than framed"] += 1
with open(os.path.join(out, "verify_report.txt"), "w") as o:
    def P(s=""): print(s); o.write(s + "\n")
    P(f"rows read: framed {n4}, final {n5}; extensions.jsonl: {sum(len(v) for v in logged.values())} entries in {len(logged)} rows")
    for scope in ("all rows", "trained rows", "rows not trained"):
        P(f"=== {scope} ===")
        for k in sorted(S[scope]): P(f"   {k}: {S[scope][k]}")
    P(f"timestamps checked: {S['all rows']['timestamped visual turns']}; turns with a valid control pair: {S['all rows']['turns with a valid control pair']}")
    P("violations by type: " + ("none" if not V else ""))
    for k in sorted(V): P(f"   {k}: {V[k]}")
    P("VERIFY " + ("PASSED" if not V and n4 == n5 and S['all rows']['timestamped visual turns'] == S['all rows']['turns with a valid control pair'] else "FAILED"))
