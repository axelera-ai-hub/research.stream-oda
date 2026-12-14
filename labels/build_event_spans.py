"""Build the event-span labels ("spans"): the base labels ("base") with high sensing extended over the whole event before each answer.
usage: python3 -I build_event_spans.py <base.jsonl> <event_spans.jsonl> <recovered_spans.jsonl> <outdir> [every=N] [nospans=1]
       [model=<tokenizer directory> cache=<3 fps cache dir>] [exclude=<file of row keys>] [name=<output file name>]

Policy. Never overwrites base. Questions, answers, row order and row metadata are unchanged, and no base turn is removed.
For each answer at time T an event start is taken from, in this order: (1) the original span annotation recovered for the
sample, when the question was asked before that span ended; (2) the TimeLens2 pass (event_spans.jsonl); (3) a fixed rule:
from the previous answer or the question, at most 5 s before T. Rows that are interval-timed in the original Streamo data
keep their base labels unless (1) applies. The seconds from the event start to T become high-rate seconds (frames at .0/.3/.7),
never earlier than the second after the question arrives (the model cannot sense high for a question it has not seen).
High-rate seconds of base are all kept. Silent turns are inserted for the new .3/.7 frames, then every sensing token is set by
the base rule: tokens in second t say hi if second t+1 is high-rate. The last second keeps its base tokens; the one before it
keeps them unless the last second is inside a new span. Rows that would exceed 256 frames get their new spans shortened
(to 11, 10, ... 1 s before the answer, the longest that fits; if none fits the row stays as in base).
With model= and cache= the same shortening also keeps every row that fits the trainer limit of 22,000 tokens in base
within that limit, so no row is lost to the length filter. Rows listed in exclude= (the span pass read a cached file that is
not the video the trainer loads) do not use their TimeLens2 spans and fall back to the fixed rule."""
import hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
PH = "<|vision_start|><|video_pad|><|vision_end|>"
TS = re.compile(r"<([\d.]+) seconds>" + re.escape(PH))
CTRL = re.compile(r"<\|(sense_hi|sense_lo|silence|start|append|carry)\|>")
SENSE = re.compile(r"<\|sense_(hi|lo)\|>")
INTERVAL_TASKS = {"event_grounding", "action_caption", "event_caption"}; INTERVAL_QA = {"llava_video", "ego_timeqa"}
BASE_SHA = "758af9b316ac660eb1065d03471fb1cbab0b094d5dae5b2774dcf8ba9e7407f1"
MAXLEN = 22000
MAXF, CAPS, FIXED = 256, (None, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, "base"), 5
NAME = "train.event_spans.jsonl"
fl = lambda x: int(math.floor(x + 1e-6))

def parse(row):
    ms = row["messages"]; turns = []
    if len(ms) % 2: raise ValueError("unpaired messages")
    for i in range(0, len(ms), 2):
        u, a = ms[i], ms[i + 1]; m = TS.match(u["content"]); s = SENSE.match(a["content"])
        if u["role"] != "user" or a["role"] != "assistant" or not m or not s: raise ValueError("invalid pair")
        t = float(m.group(1))
        turns.append(dict(t=t, sec=fl(t), slot=round(t - fl(t), 1), u=u["content"], extra=u["content"][m.end():], sense=s.group(1), rest=a["content"][s.end():], old=True))
    return turns

def answers(turns, key, sid, chunk):
    q = tq = prev = None; out = []
    for tr in turns:
        qq = tr["extra"].strip(); x = CTRL.sub("", tr["rest"]).strip()
        if qq: q, tq, prev = qq, tr["t"], None
        if not x: continue
        if q is None: out.append(dict(T=tr["t"], tq=None)); continue
        p = prev if prev is not None else tq; prev = tr["t"]
        out.append(dict(T=tr["t"], tq=tq, p=p, key=f"{key}|{sid}|{chunk}|{tr['t']}"))
    return out

def event_start(ans, model, rec, interval_row, no_model=False):
    T = ans["T"]
    if ans["tq"] is None: return None, "unchanged: no question in this row"
    if rec:
        c = [s for s in rec if s[0] <= T and ans["tq"] <= s[1]]
        if c:
            s, e = max(c, key=lambda x: x[0])
            return s, "original span" if T <= e + 3 else "original span, answer more than 3 s after its end"
    if interval_row: return None, "unchanged: interval-timed in the original data"
    m = model.get(ans["key"])
    if m and no_model: return max(ans["p"], T - FIXED), "fixed rule (the span pass read a different video)"
    if m: return m
    return max(ans["p"], T - FIXED), "fixed rule: previous answer or question, at most 5 s"

def high_seconds(ans_list, cap):
    S = set()
    for a in ans_list:
        if a["start"] is None: continue
        lo = max(fl(a["start"]), fl(a["tq"]) + 1); hi = fl(a["T"])
        if cap is not None: lo = max(lo, fl(a["T"] - cap))
        S.update(range(lo, hi + 1))
    return S

def rebuild(turns, S):
    by = defaultdict(list)
    for tr in turns: by[tr["sec"]].append(dict(tr))
    secs = sorted(by); t0, t1 = turns[0]["t"], turns[-1]["t"]
    for sec in secs:
        if sec not in S: continue
        have = {tr["slot"] for tr in by[sec]}
        for slot in (0.0, 0.3, 0.7):
            t = round(sec + slot, 1)
            if slot not in have and t0 < t < t1:
                by[sec].append(dict(t=t, sec=sec, slot=slot, u=f"<{t:.1f} seconds>{PH}", extra="", sense=None, rest=" <|silence|>", old=False))
        by[sec].sort(key=lambda tr: tr["t"])
    for k, sec in enumerate(secs):
        cur = by[sec]; keep = next(tr["sense"] for tr in cur if tr["old"])
        if k < len(secs) - 2: target = "hi" if len(by[secs[k + 1]]) == 3 else "lo"
        elif k == len(secs) - 2 and secs[-1] in S: target = "hi"
        else: target = None
        for tr in cur: tr["new_sense"] = target or (tr["sense"] if tr["old"] else keep)
    return [tr for sec in secs for tr in by[sec]], by, secs

def stretch(by, sec):
    n = 0
    while sec in by and len(by[sec]) >= 2: n += 1; sec -= 1
    return n

def main():
    base_path, spans_path, rec_path, out = sys.argv[1:5]; opt = dict(a.split("=") for a in sys.argv[5:]); every = int(opt.get("every", 1)); nospans = opt.get("nospans") == "1"
    os.makedirs(out, exist_ok=True); final = os.path.join(out, opt.get("name", NAME)); part = final + ".partial"
    L = C = None; excluded = set(l.strip() for l in open(opt["exclude"])) if opt.get("exclude") else set()
    if opt.get("model"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import token_length
        L = token_length.Length(opt["model"]); C = token_length.Cache(opt["cache"])
    to_messages = lambda tt: [m for tr in tt for m in ({"role": "user", "content": tr["u"]}, {"role": "assistant", "content": f"<|sense_{tr['new_sense']}|>{tr['rest']}"})]
    if os.path.exists(final) or os.path.exists(part): raise FileExistsError("refusing to overwrite " + final)
    model = {}; rec = {}
    if not nospans:
        for l in open(spans_path):
            r = json.loads(l); model[r["key"]] = (r["start"], "TimeLens2: " + r["method"] + (", whole-clip reply" if r.get("whole_clip_reply") else ""))
        for l in open(rec_path):
            r = json.loads(l)
            if r.get("spans"): rec[(r["key"], str(r["sample_id"]))] = r["spans"]
    G = defaultdict(Counter); M = defaultdict(Counter); caps = Counter(); hin, hout = hashlib.sha256(), hashlib.sha256(); n = kept = 0; examples = []
    with open(base_path, "rb") as src, open(part, "wb") as dst, open(os.path.join(out, "shortened_rows.jsonl"), "w") as osh:
        for raw in src:
            n += 1; hin.update(raw)
            if (n - 1) % every: continue
            row = json.loads(raw); task, source, sid = row["task_type"], row["source"], str(row["sample_id"]); key = f"{task} / {source}"
            interval_row = task.lower() in INTERVAL_TASKS or (task.lower() == "qa" and source.lower() in INTERVAL_QA)
            turns = parse(row); al = answers(turns, key, sid, row.get("chunk_index", 0))
            no_model = f"{key}|{sid}|{row.get('chunk_index', 0)}" in excluded
            for a in al: a["start"], a["method"] = (None, "unchanged") if nospans else event_start(a, model, rec.get((key, sid)), interval_row, no_model)
            tl = l_base = None
            if L:
                c = C.resolve(row["videos"][0])
                if c["name"]:
                    tl = lambda msgs, c=c: L.row(msgs, c["tokens"]) + 2 * (len(msgs) // 2) - 1
                    l_base = tl(row["messages"])
                    if l_base > MAXLEN: tl = None
            old_by = defaultdict(list)
            for tr in turns: old_by[tr["sec"]].append(tr)
            for cap in CAPS:
                S = set() if cap == "base" else high_seconds(al, cap); new, by, secs = rebuild(turns, S); msgs = to_messages(new)
                l_spans = tl(msgs) if tl and len(new) != len(turns) else l_base
                if cap == "base" or (len(new) <= MAXF and (not tl or l_spans <= MAXLEN)): break
            if cap is not None:
                caps[str(cap)] += 1; want = len(rebuild(turns, high_seconds(al, None))[0])
                osh.write(json.dumps(dict(line=n, key=key, sample_id=sid, chunk_index=row.get("chunk_index", 0), frames_base=len(turns), frames_wanted=want, cap=cap, frames_spans=len(new), limit="256 frames" if want > MAXF and not (tl and l_base <= MAXLEN) else "22000 tokens", tokens_base=l_base, tokens_spans=l_spans)) + "\n")
            row["messages"] = msgs
            data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode(); dst.write(data); hout.update(data); kept += 1
            g = G[key]; changed = data != raw
            g["rows"] += 1; g["rows changed"] += changed; g["frames base"] += len(turns); g["frames spans"] += len(new); g["seconds"] += len(secs)
            g["high seconds base"] += sum(len(old_by[s]) >= 2 for s in secs); g["high seconds spans"] += sum(len(by[s]) >= 2 for s in secs)
            g["tokens changed"] += sum(tr["old"] and tr["new_sense"] != tr["sense"] for tr in new); g["answers"] += len(al)
            for a in al:
                m = M[a["method"]]; b, c = stretch(old_by, fl(a["T"])), stretch(by, fl(a["T"])); m["answers"] += 1; m["base high s"] += b; m["spans high s"] += c; m["longer"] += c > b; m[("len", min(c, 13))] += 1
            if changed and len(examples) < 6 and len(turns) < 40 and (n // every) % 7 == 0:
                f = lambda tt, k: " ".join(f"{t['t']:g}{'H' if t[k] == 'hi' else 'L'}{'?' if t['extra'].strip() else ''}{'*' if CTRL.sub('', t['rest']).strip() else ''}" for t in tt)
                examples.append(f"{key} {sid}: " + "; ".join(f"answer at {a['T']:g} start {a['start']} ({a['method']})" for a in al) + "\n   base: " + f(turns, "sense") + "\n   spans: " + f(new, "new_sense"))
            if n % 50000 == 0: print(n, "rows", flush=True)
    if every == 1 and hin.hexdigest() != BASE_SHA: raise RuntimeError("input is not the base label file; output left as .partial")
    os.rename(part, final)
    with open(os.path.join(out, "build_summary.txt"), "w") as o:
        def P(s=""): print(s); o.write(s + "\n")
        T = Counter()
        for g in G.values(): T.update(g)
        P(f"rows {kept} (every {every}); rows changed {T['rows changed']}; answers {T['answers']}; base tokens changed {T['tokens changed']}")
        P(f"frames base {T['frames base']} -> spans {T['frames spans']} (+{100 * (T['frames spans'] / T['frames base'] - 1):.1f}%); high-rate seconds {100 * T['high seconds base'] / T['seconds']:.1f}% -> {100 * T['high seconds spans'] / T['seconds']:.1f}%")
        P(f"rows with shortened spans (256-frame or 22,000-token limit), by seconds kept: {dict(caps)}; rows without TimeLens2 spans because of a video mismatch: {len(excluded)}")
        P(); P("%-52s %7s %8s %8s %9s %9s %8s" % ("task / source", "rows", "changed", "frames+", "high base", "high spans", "fr/row"))
        for k in sorted(G):
            g = G[k]; P("%-52s %7d %7.0f%% %7.0f%% %8.1f%% %8.1f%% %8.0f" % (k[:52], g["rows"], 100 * g["rows changed"] / g["rows"], 100 * (g["frames spans"] / g["frames base"] - 1), 100 * g["high seconds base"] / g["seconds"], 100 * g["high seconds spans"] / g["seconds"], g["frames spans"] / g["rows"]))
        P(); P("%-62s %8s %8s %9s %9s   high-rate seconds before the answer in spans: 1 2 3 4-5 6-8 9+" % ("event start taken from", "answers", "longer", "base mean", "spans mean"))
        for k, m in sorted(M.items(), key=lambda x: -x[1]["answers"]):
            a = m["answers"]; L = lambda lo, hi: 100 * sum(m[("len", i)] for i in range(lo, hi + 1)) / a
            P("%-62s %8d %7.0f%% %8.1fs %8.1fs   %3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%%" % (k[:62], a, 100 * m["longer"] / a, m["base high s"] / a, m["spans high s"] / a, L(0, 1), L(2, 2), L(3, 3), L(4, 5), L(6, 8), L(9, 13)))
        P(); P("examples (H/L = token on that frame, ? = question, * = answer)")
        for e in examples: P(e)
    json.dump(dict(dataset_version=os.path.basename(final).replace("train.", "").replace(".jsonl", ""), token_budget=MAXLEN if L else None, excluded_rows=len(excluded), path=final, sha256=hout.hexdigest(), rows=kept, every=every, source=base_path, source_sha256=hin.hexdigest(), event_spans=spans_path, recovered_spans=rec_path, shortened_rows=dict(caps), policy=__doc__), open(os.path.join(out, "build_manifest.json"), "w"), indent=2)
    print("DONE", final, hout.hexdigest())

if __name__ == "__main__": main()
