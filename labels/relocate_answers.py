"""Build the answer-time labels ("timed") from the event-span labels ("spans"): every answer sits on the frame of its original time instead of a hash-chosen frame.
usage: python3 -I relocate_answers.py <spans.jsonl> <Streamo-Instruct-465K dir> <outdir> <name> [every=N]

Policy. Frames, questions, sensing tokens, row order and row metadata are those of spans; only the speech part of the assistant
turns moves, and only inside its own second. The original Streamo times are whole seconds, so the frame of an answer is the .0
frame of its second. Exceptions, in this order: (1) an answer is never placed before its own question: when that question
arrives on a later frame of the same second the answer goes on the question's frame; (2) when the original time is later than
the last frame of the row the answer goes on the last frame of the row (the closest one); (3) two answers in one second keep
the original order, the second one on the next frame. The question an answer belongs to is taken from the original entry
(response i answers question i) when the row matches one, otherwise it is the latest question before the answer in spans."""
import hashlib, json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_event_spans as B
SRC_SHA = "993b32f0cf2a415b210fef78a19cc70ab7c713b5662349f4657e4e5a1c7995f8"; SIL = " <|silence|>"
norm = lambda s: re.sub(r"\s+", " ", s or "").strip().lower()
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
def rtime(r): return num(r.get("time")) if num(r.get("time")) is not None else num(r.get("end_time"))
def load_orig(odir):
    orig = defaultdict(list)
    for sub in sorted(os.listdir(odir)):
        p = os.path.join(odir, sub)
        if not os.path.isdir(p) or sub.startswith("."): continue
        for fn in sorted(f for f in os.listdir(p) if f.endswith(".json")):
            for e in json.load(open(os.path.join(p, fn))): orig[(sub, e.get("video_name"))].append(e)
    return orig
def pick(cands, qtexts, atexts):
    """the original entry with the same first question and the most answers in common"""
    best = None; want = Counter(atexts)
    for c in cands:
        q = c.get("question") or []
        if not q or not qtexts or norm(q[0].get("content")) != qtexts[0]: continue
        score = (sum((Counter(norm(r.get("content")) for r in c.get("response", [])) & want).values()), -abs(len(c.get("response", [])) - len(atexts)), [norm(x.get("content")) for x in q] == qtexts)
        if best is None or score > best[0]: best = (score, c)
    return best[1] if best else None

def main():
    src, odir, out, name = sys.argv[1:5]; opt = dict(a.split("=") for a in sys.argv[5:]); every = int(opt.get("every", 1))
    os.makedirs(out, exist_ok=True); final = os.path.join(out, name); part = final + ".partial"
    if os.path.exists(final) or os.path.exists(part): raise FileExistsError("refusing to overwrite " + final)
    orig = load_orig(odir); G = defaultdict(Counter); hin, hout = hashlib.sha256(), hashlib.sha256(); n = kept = 0; examples = []
    with open(src, "rb") as f, open(part, "wb") as dst, open(os.path.join(out, "moved_answers.jsonl"), "w") as log:
        for raw in f:
            n += 1; hin.update(raw)
            if (n - 1) % every: continue
            row = json.loads(raw); task, source = row["task_type"], row["source"]; key = f"{task} / {source}"; g = G[key]; turns = B.parse(row)
            Qi = [i for i, t in enumerate(turns) if t["extra"].strip()]; Ai = [i for i, t in enumerate(turns) if B.CTRL.sub("", t["rest"]).strip()]
            qtexts = [norm(turns[i]["extra"]) for i in Qi]; atexts = [norm(B.CTRL.sub("", turns[i]["rest"])) for i in Ai]
            own = {}; rank = {}; late = set(); last_t = turns[-1]["t"]
            for i in Ai: own[i] = max((q for q in Qi if q <= i), default=None)          # default: latest question before the answer
            e = pick(orig.get((task.lower(), row.get("video_name")), []), qtexts, atexts); g["rows"] += 1; g["answers"] += len(Ai); g["rows matched to an original entry"] += e is not None
            if e is not None:
                oq = e.get("question", []); orr = e.get("response", []); used = set(); same_q = [norm(x.get("content")) for x in oq] == qtexts
                for i, txt in zip(Ai, atexts):
                    ks = [k for k, r in enumerate(orr) if k not in used and norm(r.get("content")) == txt and rtime(r) is not None]
                    if not ks: continue
                    k = min(ks, key=lambda k: abs(rtime(orr[k]) - turns[i]["t"])); used.add(k); rank[i] = k; g["answers matched to an original response"] += 1
                    if rtime(orr[k]) > last_t: late.add(i)
                    if not same_q: continue
                    qi = k if len(oq) == len(orr) else max((j for j, x in enumerate(oq) if num(x.get("time")) is not None and num(x["time"]) <= rtime(orr[k])), default=None)
                    if qi is None: continue
                    if Qi[qi] > i: g["original question comes after the answer in the row (attribution not used)"] += 1; continue
                    if Qi[qi] != own[i]: g["answers given back to their original question"] += 1
                    own[i] = Qi[qi]
            by = defaultdict(list)
            for i, t in enumerate(turns): by[t["sec"]].append(i)
            changed = False
            for sec, idxs in by.items():
                ans = [i for i in idxs if i in own]
                if not ans: continue
                order = sorted(ans, key=lambda i: rank[i]) if all(i in rank for i in ans) else ans
                if order != ans: g["seconds with two answers put back in the original order"] += 1
                place = {}; taken = -1; ok = True
                for i in order:
                    if own[i] is None: ok = False; break
                    lo = idxs.index(own[i]) if own[i] in idxs else 0
                    pos = max(lo, taken + 1)
                    if i in late and i == order[-1] and sec == turns[-1]["sec"]: pos = len(idxs) - 1
                    if pos >= len(idxs): ok = False; break
                    place[idxs[pos]] = i; taken = pos
                if not ok: g["seconds left as they were (no free frame or no question)"] += 1; continue
                rests = {i: turns[i]["rest"] for i in ans}
                for p in idxs:
                    new = rests[place[p]] if p in place else SIL
                    if turns[p]["rest"] != new and p not in place and p not in own: raise ValueError(f"line {n}: non-silent frame without an answer")
                    turns[p]["rest"] = new
                for p, i in place.items():
                    d = idxs.index(p) - idxs.index(i); slot = turns[p]["slot"]
                    why = "last frame of the row (original time is after the row)" if (i in late and sec == turns[-1]["sec"] and p == idxs[-1]) else "question frame" if own[i] == p else "after another answer" if idxs.index(p) > 0 and (own[i] not in idxs or idxs.index(own[i]) < idxs.index(p)) else ".0 frame"
                    g[f"answers on: {why}"] += 1; g[f"answers moved {'earlier' if d < 0 else 'later' if d > 0 else 'not at all'}"] += 1; g[f"answer frame {slot}"] += 1
                    if d:
                        changed = True; log.write(json.dumps(dict(line=n, key=key, sample_id=str(row["sample_id"]), second=sec, frame_before=turns[i]["t"], frame_after=turns[p]["t"], reason=why, question_frame=turns[own[i]]["t"])) + "\n")
                        if any(q in idxs and idxs.index(p) < idxs.index(q) <= idxs.index(i) for q in Qi): g["answers moved back before a later question of the same second"] += 1
            if changed:
                row["messages"] = [m for tr in turns for m in ({"role": "user", "content": tr["u"]}, {"role": "assistant", "content": f"<|sense_{tr['sense']}|>{tr['rest']}"})]
                data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode(); g["rows changed"] += 1
                if len(examples) < 8 and len(turns) < 30 and n % 11 == 0:
                    old = B.parse(json.loads(raw)); f2 = lambda tt: " ".join(f"{t['t']:g}{'?' if t['extra'].strip() else ''}{'*' if B.CTRL.sub('', t['rest']).strip() else ''}" for t in tt)
                    examples.append(f"{key} {row['sample_id']}\n   spans: {f2(old)}\n   timed: {f2(turns)}")
            else: data = raw
            dst.write(data); hout.update(data); kept += 1
            if n % 50000 == 0: print(n, "rows", flush=True)
    if every == 1 and hin.hexdigest() != SRC_SHA: raise RuntimeError("input is not the spans file; output left as .partial")
    os.rename(part, final); T = Counter()
    for g in G.values(): T.update(g)
    with open(os.path.join(out, "relocation_summary.txt"), "w") as o:
        def P(s=""): print(s); o.write(s + "\n")
        P(f"rows {kept} (every {every})")
        for k in sorted(T): P(f"   {k}: {T[k]}")
        P(); P("%-48s %7s %8s %8s %8s %8s %8s %8s" % ("task / source", "rows", "changed", "answers", "on .0", "on .3", "on .7", "moved"))
        for k in sorted(G, key=lambda k: -G[k]["rows"]):
            g = G[k]; P("%-48s %7d %8d %8d %8d %8d %8d %8d" % (k[:48], g["rows"], g["rows changed"], g["answers"], g["answer frame 0.0"], g["answer frame 0.3"], g["answer frame 0.7"], g["answers moved earlier"] + g["answers moved later"]))
        P(); P("examples (? = question, * = answer)")
        for x in examples: P(x)
    json.dump(dict(dataset_version=name.replace("train.", "").replace(".jsonl", ""), path=final, sha256=hout.hexdigest(), rows=kept, every=every, source=src, source_sha256=hin.hexdigest(), original_annotation=odir, policy=__doc__), open(os.path.join(out, "build_manifest.json"), "w"), indent=2)
    print("DONE", final, hout.hexdigest())
if __name__ == "__main__": main()
