"""Fixed held-out panel for the in-run evaluations: NExT-GQA and TACoS clips from videos that no label row uses.
usage: python3 -I build_panel.py <videomind_annotations_dir> <label.jsonl> <cache_dir> <cache_listing.txt> <out_panel.jsonl> <n_nextgqa> <n_tacos_per_video>
NExT-GQA item: question asked one second before the annotated span starts, stream from 20 s before the question to 8 s after the span.
TACoS item: training prompt (template taken from the label rows) at 0.0, stream from 0 to 10 s after the span."""
import csv, hashlib, json, math, os, re, sys
from collections import defaultdict
V, lab, cache_dir, lst, out, n_next, n_tacos = sys.argv[1:8]; n_next, n_tacos = int(n_next), int(n_tacos)
used = set(); templates = defaultdict(int)
with open(lab) as f:
    for l in f:
        m = re.search(r'"videos":\s*\["([^"]+)"', l)
        if m: used.add(os.path.splitext(os.path.basename(m.group(1)))[0])
        if '"source": "tacos"' in l or '"source":"tacos"' in l:
            r = json.loads(l); q = r["messages"][0]["content"].split("<|vision_end|>")[-1].strip(); a, b = q.find("'"), q.rfind("'")
            if 0 <= a < b: templates[q[:a + 1] + "{}" + q[b:]] += 1
templates = [t for t, n in sorted(templates.items(), key=lambda x: -x[1]) if n >= 20]
cache = defaultdict(list)
for l in open(lst):
    l = l.strip()
    if l.endswith(".compact.avi"): cache[l[:-12].split("__")[0]].append(l)
def marker(name):
    p = os.path.join(cache_dir, name + ".done")
    return dict(x.split("=", 1) for x in open(p).read().splitlines() if "=" in x) if os.path.exists(p) else {}
def pick_cache(stem, duration, hint):
    best = None
    for name in sorted(cache.get(stem, [])):
        m = marker(name)
        if not m or abs(float(m.get("extraction_fps", 0)) - 3.0) > 1e-9: continue
        fr = int(m["frames"]); ok = abs(fr / 3 - duration) <= 2.0 and hint.lower() in m.get("source_path", "").lower()
        if ok: best = dict(avi=name, frames=fr, source_path=m.get("source_path")); break
    return best
items = []
# NExT-GQA
cand = []
for split in ("val", "test"):
    g = json.load(open(f"{V}/nextgqa/gsub_{split}.json")); qa = {}
    for r in csv.DictReader(open(f"{V}/nextgqa/{split}.csv")): qa[(r["video_id"], r["qid"])] = r
    for vid, info in g.items():
        if vid in used or vid not in cache: continue
        for qid, spans in info["location"].items():
            if len(spans) != 1 or (vid, qid) not in qa: continue
            s, e = spans[0]; d = float(info["duration"])
            if e - s >= 5 and s >= 4 and d - e >= 8: cand.append((hashlib.sha1(f"{vid}|{qid}".encode()).hexdigest(), split, vid, qid, s, e, d, qa[(vid, qid)]))
seen = set()
for h, split, vid, qid, s, e, d, r in sorted(cand):
    if vid in seen: continue
    c = pick_cache(vid, d, "next")
    if not c: continue
    tq = int(math.floor(s)) - 1; t0 = max(0, tq - 20); t1 = min(int(c["frames"] / 3) - 1, int(math.ceil(e)) + 8)
    if t1 < math.ceil(e) + 5: continue
    seen.add(vid); items.append(dict(id=f"nextgqa_{split}_{vid}_{qid}", source="NExT-GQA", split=split, video=vid, qtype=r["type"], question=r["question"], reference=r["answer"], question_time=float(tq), span=[s, e], stream=[t0, t1], duration=d, **c))
    if len(seen) == n_next: break
# TACoS
rows = defaultdict(list)
for l in open(f"{V}/tacos/train.jsonl"):
    r = json.loads(l); vid = os.path.splitext(str(r["vid"]))[0]
    if vid in used or vid not in cache or len(r["relevant_windows"]) != 1: continue
    s, e = r["relevant_windows"][0]
    if 4 <= e - s <= 35 and e <= 95 and s >= 4 and r["duration"] - e >= 12: rows[vid].append((hashlib.sha1(f"{vid}|{r['qid']}".encode()).hexdigest(), r, s, e))
k = 0
for vid in sorted(rows):
    c = pick_cache(vid, rows[vid][0][1]["duration"], "tacos"); chosen = []
    if not c: continue
    for h, r, s, e in sorted(rows[vid]):
        if any(not (e + 3 < s2 or e2 + 3 < s) for _, s2, e2 in chosen): continue
        chosen.append((r, s, e))
        if len(chosen) == n_tacos: break
    for r, s, e in chosen:
        q = templates[k % len(templates)].format(r["query"].strip().rstrip(".")); k += 1
        items.append(dict(id=f"tacos_{vid}_{r['qid']}", source="tacos", video=vid, question=q, reference=None, event=r["query"], question_time=0.0, span=[s, e], stream=[0, int(math.ceil(e)) + 10], duration=r["duration"], **c))
with open(out, "w") as o:
    for it in items: o.write(json.dumps(it, ensure_ascii=False) + "\n")
print("tacos prompt templates:", len(templates)); [print("  ", t) for t in templates]
print("NExT-GQA candidates:", len(cand), "| items:", sum(i["source"] == "NExT-GQA" for i in items), "| TACoS videos:", sorted(rows), "| items:", sum(i["source"] == "tacos" for i in items))
for it in items: print(it["id"], "| q@", it["question_time"], "| span", it["span"], "| stream", it["stream"], "|", it["question"][:90], "| ref:", it["reference"])
