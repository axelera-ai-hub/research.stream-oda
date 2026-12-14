"""Build the answer-frame labels ("framed") from the answer-time labels ("timed"): every QA answer sits on a frame drawn uniformly, with a fixed seed, among the valid frames of its second.
usage: python3 -I place_answer_frames.py <timed.jsonl> <Streamo-Instruct-465K dir> <recovered_spans.jsonl> <outdir> <name> [every=N] [seed=N]

Policy. Only rows with task_type QA change, and in them only the speech part of assistant turns (the start tag with its text, or
silence) moves, inside its own second. Frames, timestamps, questions, the sensing token of every frame, row order and row fields
are those of timed. The valid frames of an answer are the observed frames of its second (one in a low-rate second, up to three in
a high-rate one) that are (a) not before the frame on which its own question arrives, (b) before the frame of any later question
of that second, so the answer stays paired with its own question, and (c) not before an evidence boundary that falls inside that
second (the end of the original span annotation recovered for the sample; frame times are sec, sec+1/3, sec+2/3; span starts are
not used, because many rows ask and answer at the start of the span by design). Answers of
one second are assigned together: all assignments that keep their order and give each a valid frame are listed and one is drawn.
An answer stays where timed has it, and is logged with the reason, when: no frame is valid, no ordered assignment exists, its
original time is after the row (it is on the last frame), its second is not the second of its original time, or no question
precedes it. No original answer time has sub-second precision, so there is no verified sub-second answer time to keep; the
sub-second facts that exist (question arrival frames, span boundaries) enter as (a)-(c). The question an answer belongs to is
taken from the original entry (response i answers question i) when the row matches one, otherwise it is the latest question
before the answer."""
import hashlib, itertools, json, os, random, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_event_spans as B, relocate_answers as R
SRC_SHA = "85541742260f7132d3871941b67e50840f22f7b36e3e02c9dc2e35ec63b12304"; SIL = " <|silence|>"
FT = {0.0: 0.0, 0.3: 1 / 3, 0.7: 2 / 3}

def main():
    src, odir, recp, out, name = sys.argv[1:6]; opt = dict(a.split("=") for a in sys.argv[6:]); every = int(opt.get("every", 1)); seed = int(opt.get("seed", 20261203))
    os.makedirs(out, exist_ok=True); final = os.path.join(out, name); part = final + ".partial"
    if os.path.exists(final) or os.path.exists(part): raise FileExistsError("refusing to overwrite " + final)
    orig = R.load_orig(odir); rec = {}
    for l in open(recp):
        r = json.loads(l)
        if r.get("spans"): rec[(r["key"], str(r["sample_id"]))] = r["spans"]
    G = defaultdict(Counter); hin, hout = hashlib.sha256(), hashlib.sha256(); n = kept = 0; examples = []
    with open(src, "rb") as f, open(part, "wb") as dst, open(os.path.join(out, "placements.jsonl"), "w") as log:
        for raw in f:
            n += 1; hin.update(raw)
            if (n - 1) % every: continue
            row = json.loads(raw); task, source, sid = row["task_type"], row["source"], str(row["sample_id"]); key = f"{task} / {source}"; kept += 1
            if task != "QA": dst.write(raw); hout.update(raw); continue
            g = G[key]; turns = B.parse(row); g["rows"] += 1
            Qi = [i for i, t in enumerate(turns) if t["extra"].strip()]; Ai = [i for i, t in enumerate(turns) if B.CTRL.sub("", t["rest"]).strip()]; Aset = set(Ai)
            qtexts = [R.norm(turns[i]["extra"]) for i in Qi]; atexts = [R.norm(B.CTRL.sub("", turns[i]["rest"])) for i in Ai]
            own = {i: max((q for q in Qi if q <= i), default=None) for i in Ai}; rank = {}; late = set(); other = set(); last_t = turns[-1]["t"]
            e = R.pick(orig.get((task.lower(), row.get("video_name")), []), qtexts, atexts)
            if e is not None:
                oq = e.get("question", []); orr = e.get("response", []); used = set(); same_q = [R.norm(x.get("content")) for x in oq] == qtexts
                for i, txt in zip(Ai, atexts):
                    ks = [k for k, r in enumerate(orr) if k not in used and R.norm(r.get("content")) == txt and R.rtime(r) is not None]
                    if not ks: continue
                    k = min(ks, key=lambda k: abs(R.rtime(orr[k]) - turns[i]["t"])); used.add(k); rank[i] = k; ot = R.rtime(orr[k])
                    if ot > last_t: late.add(i)
                    elif B.fl(ot) != turns[i]["sec"]: other.add(i)
                    if not same_q: continue
                    qi = k if len(oq) == len(orr) else max((j for j, x in enumerate(oq) if R.num(x.get("time")) is not None and R.num(x["time"]) <= ot), default=None)
                    if qi is None or Qi[qi] > i: continue
                    own[i] = Qi[qi]
            bound = {}
            for s, en in rec.get((key, sid), []): bound[B.fl(en)] = max(bound.get(B.fl(en), 0.0), en)
            by = defaultdict(list)
            for i, t in enumerate(turns): by[t["sec"]].append(i)
            changed = False
            for sec, idxs in by.items():
                ans = [i for i in idxs if i in Aset]
                if not ans: continue
                order = sorted(ans, key=lambda i: rank[i]) if all(i in rank for i in ans) else ans
                if order != ans: g["seconds whose answers are not in the original order in timed"] += 1
                V = {}; why = {}
                for i in order:
                    cur = idxs.index(i)
                    if own[i] is None: V[i] = [cur]; why[i] = "kept: no question before the answer"; continue
                    if i in late: V[i] = [cur]; why[i] = "kept: original time is after the row"; continue
                    if i in other: V[i] = [cur]; why[i] = "kept: not in the second of its original time"; continue
                    lo = idxs.index(own[i]) if own[i] in idxs else 0
                    lq = [idxs.index(q) for q in Qi if q in idxs and q > own[i]]; hi = (min(lq) - 1) if lq else len(idxs) - 1
                    v = [p for p in range(lo, hi + 1) if sec + FT[turns[idxs[p]]["slot"]] >= bound.get(sec, 0.0) - 1e-6]
                    if not v:
                        no_window = lo > hi; no_frame = not [p for p in range(len(idxs)) if sec + FT[turns[idxs[p]]["slot"]] >= bound.get(sec, 0.0) - 1e-6]
                        why[i] = "no valid frame: " + ("a later question arrives on or before every frame after its own question" if no_window else "the evidence boundary is after the last frame of the second" if no_frame else "the frames after the evidence boundary are not before the later question")
                        V[i] = [cur]
                    else: V[i] = v
                combos = [c for c in itertools.product(*(V[i] for i in order)) if all(a < b for a, b in zip(c, c[1:]))]
                if not combos:
                    g["seconds without a valid ordered assignment (left as in timed)"] += 1
                    for i in ans:
                        why[i] = why.get(i, "no valid ordered assignment in this second")
                    place = {i: idxs.index(i) for i in ans}; elig = {i: [idxs.index(i)] for i in ans}
                else:
                    c = combos[random.Random(f"{seed}|{n}|{sid}|{row.get('chunk_index', 0)}|{sec}").randrange(len(combos))]
                    place = dict(zip(order, c)); elig = {i: sorted({cc[k] for cc in combos}) for k, i in enumerate(order)}
                rests = {i: turns[i]["rest"] for i in ans}; at = {idxs[p]: i for i, p in place.items()}
                if len(at) != len(ans): raise ValueError(f"line {n}: two answers on one frame")
                for p in idxs:
                    new = rests[at[p]] if p in at else SIL
                    if p not in Aset and turns[p]["rest"] != SIL: raise ValueError(f"line {n}: non-silent frame without an answer")
                    if turns[p]["rest"] != new: changed = True
                    turns[p]["rest"] = new
                for i in ans:
                    p = idxs[place[i]]; st = why.get(i, "seeded"); ne = len(elig[i]); slot = turns[p]["slot"]
                    g["answers"] += 1; g[f"status: {st}"] += 1; g[f"eligible {ne}, frame {slot}"] += 1; g["answers moved" if p != i else "answers not moved"] += 1
                    if len(ans) > 1: g["answers assigned together with another answer of the second"] += 1
                    log.write(json.dumps(dict(line=n, key=key, sample_id=sid, chunk_index=row.get("chunk_index", 0), second=sec, frames=[turns[x]["slot"] for x in idxs], eligible=[turns[idxs[x]]["slot"] for x in elig[i]], frame_before=turns[i]["t"], frame_after=turns[p]["t"], status=st, sense=turns[p]["sense"], question_frame=None if own[i] is None else turns[own[i]]["t"], boundary=bound.get(sec), together=len(ans))) + "\n")
            if changed:
                row["messages"] = [m for tr in turns for m in ({"role": "user", "content": tr["u"]}, {"role": "assistant", "content": f"<|sense_{tr['sense']}|>{tr['rest']}"})]
                data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode(); g["rows changed"] += 1
                if len(examples) < 8 and len(turns) < 30 and n % 11 == 0:
                    old = B.parse(json.loads(raw)); f2 = lambda tt: " ".join(f"{t['t']:g}{'H' if t['sense'] == 'hi' else 'L'}{'?' if t['extra'].strip() else ''}{'*' if B.CTRL.sub('', t['rest']).strip() else ''}" for t in tt)
                    examples.append(f"{key} {sid}\n   timed: {f2(old)}\n   framed: {f2(turns)}")
            else: data = raw
            dst.write(data); hout.update(data)
            if n % 50000 == 0: print(n, "rows", flush=True)
    if every == 1 and hin.hexdigest() != SRC_SHA: raise RuntimeError("input is not the timed file; output left as .partial")
    os.rename(part, final); T = Counter()
    for g in G.values(): T.update(g)
    with open(os.path.join(out, "placement_summary.txt"), "w") as o:
        def P(s=""): print(s); o.write(s + "\n")
        P(f"rows written {kept} (every {every}); seed {seed}; QA rows {T['rows']}; QA rows changed {T['rows changed']}")
        for k in sorted(T): P(f"   {k}: {T[k]}")
        P(); P("%-48s %7s %8s %8s %8s" % ("task / source", "rows", "changed", "answers", "moved"))
        for k in sorted(G, key=lambda k: -G[k]["rows"]): g = G[k]; P("%-48s %7d %8d %8d %8d" % (k[:48], g["rows"], g["rows changed"], g["answers"], g["answers moved"]))
        P(); P("examples (H/L = sensing token, ? = question, * = answer)")
        for x in examples: P(x)
    json.dump(dict(dataset_version=name.replace("train.", "").replace(".jsonl", ""), path=final, sha256=hout.hexdigest(), rows=kept, every=every, seed=seed, source=src, source_sha256=hin.hexdigest(), original_annotation=odir, recovered_spans=recp, policy=__doc__), open(os.path.join(out, "build_manifest.json"), "w"), indent=2)
    print("DONE", final, hout.hexdigest())
if __name__ == "__main__": main()
