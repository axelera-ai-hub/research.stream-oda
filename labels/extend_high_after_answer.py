"""Build the final labels ("final") from the answer-frame labels ("framed"): high-rate sensing continues after an answer for as long as the recovered original span of the sample runs on.
usage: python3 -I extend_high_after_answer.py <framed.jsonl> <recovered_spans.jsonl> <accepted_ids> <model_dir> <cache_dir> <audit_code_dir> <outdir> <name>
For an answer in second T and a span [s, e] with s - 1 <= answer time and e after second T, seconds T+1 .. ceil(e)-1 (inside the row)
become high-rate: silent .3/.7 frames are inserted and every sensing token is set again by the base rule (build_event_spans.rebuild), so the
tokens of T, last frame included, now say hi. Answers, questions, timestamps of existing frames and row fields are unchanged. A row
that would pass 256 frames or 22,000 tokens gets its extension cut second by second until it fits. Self-check on every changed row."""
import hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, sys.argv[6])
import build_event_spans as B, token_length
from audit_manifest import analyze
src, recp, accp, model, cache, _, out, name = sys.argv[1:9]; os.makedirs(out, exist_ok=True); final = os.path.join(out, name)
if os.path.exists(final): raise FileExistsError(final)
ZERO = ("interior_schedule_mismatch", "conflicting_discourse_tags", "silence_with_text", "non_increasing_timestamp", "gap_between_seconds", "off_grid_timestamp", "assistant_sense_count_invalid", "sense_not_prefix", "visual_timestamp_invalid", "assistant_without_timestamp")
OKA = re.compile(r"^<\|sense_(hi|lo)\|> (<\|silence\|>|<\|start\|> \S.*)$", re.S)
acc = set(open(accp).read().split("\n")) - {""}; rec = {}
for l in open(recp):
    r = json.loads(l)
    if r.get("spans"): rec[(r["key"], str(r["sample_id"]))] = r["spans"]
L = token_length.Length(model); Cc = token_length.Cache(cache); G = defaultdict(Counter); hout = hashlib.sha256(); log = open(os.path.join(out, "extensions.jsonl"), "w")
with open(src, "rb") as f, open(final + ".partial", "wb") as dst:
    for n, raw in enumerate(f, 1):
        row = json.loads(raw); key = f"{row['task_type']} / {row['source']}"; sid = str(row["sample_id"]); sp = rec.get((key, sid)); data = raw
        if sp:
            tr = f"{row['source']}:{sid}" in acc; g = G[key, tr]; turns = B.parse(row); last = turns[-1]["sec"]; g["rows with a span"] += 1
            Ai = [t for t in turns if B.CTRL.sub("", t["rest"]).strip()]; g["answers"] += len(Ai); want = {}
            for t in Ai:
                c = [x for x in sp if x[0] - 1 <= t["t"] and math.ceil(x[1]) - 1 >= t["sec"] + 1]
                if not c: g["answers: span does not run past the answer second"] += 1; continue
                hi = min(max(math.ceil(x[1]) - 1 for x in c), last)
                if hi < t["sec"] + 1: g["answers: row ends in the answer second"] += 1; continue
                want[t["t"]] = (t["sec"], hi)
            if want:
                c = Cc.resolve(row["videos"][0]); tl = (lambda m: L.row(m, c["tokens"]) + 2 * (len(m) // 2) - 1) if c["name"] else None
                l0 = tl(row["messages"]) if tl else None; cut = 0; nold = len(turns)
                while True:
                    S = set()
                    for T, hi in want.values(): S.update(range(T + 1, hi - cut + 1))
                    new, by, secs = B.rebuild(turns, S); msgs = [m for t in new for m in ({"role": "user", "content": t["u"]}, {"role": "assistant", "content": f"<|sense_{t['new_sense']}|>{t['rest']}"})]
                    if not S or (len(new) <= 256 and (tl is None or l0 > 22000 or tl(msgs) <= 22000)) or len(new) == nold: break
                    cut += 1
                if msgs != row["messages"]:
                    new_row = dict(row, messages=msgs); st = analyze(new_row); old = [(t["u"], t["rest"]) for t in turns]; kept = [(t["u"], t["rest"]) for t in new if t["old"]]
                    assert old == kept and all(t["rest"] == " <|silence|>" and not t["extra"] for t in new if not t["old"]) and not any(st[k] for k in ZERO) and all(OKA.match(m["content"]) for m in msgs[1::2]), f"self-check failed line {n}"
                    assert list(new_row) == list(row)
                    data = (json.dumps(new_row, ensure_ascii=False, separators=(",", ":")) + "\n").encode(); g["rows changed"] += 1; g["frames added"] += len(new) - nold; g["rows with a shortened extension"] += cut > 0
                    for at, (T, hi) in want.items():
                        got = sum(1 for s in range(T + 1, hi + 1) if len(by[s]) == 3); g["answers extended" if got else "answers: no frame could be added"] += 1; g["high-rate seconds added after answers"] += got
                        tok = [t["new_sense"] for t in new if t["sec"] == T]; g["answer second: last frame now says hi"] += tok[-1] == "hi"
                        log.write(json.dumps(dict(line=n, key=key, sample_id=sid, trained=tr, answer=at, wanted_until=hi, high_seconds_added=got, cut=cut, tokens_answer_second=tok, frames_before=nold, frames_after=len(new))) + "\n")
                else: g["rows unchanged (no frame could be added)"] += 1
        dst.write(data); hout.update(data)
os.rename(final + ".partial", final); T = Counter()
with open(os.path.join(out, "extension_summary.txt"), "w") as o:
    def P(s=""): print(s); o.write(s + "\n")
    for scope in (True, False):
        P(f"=== {'rows accepted by the trainer' if scope else 'rows the trainer does not use'} ===")
        for (key, tr) in sorted(G):
            if tr != scope: continue
            P(f" {key}"); [P(f"    {k}: {v}") for k, v in sorted(G[key, tr].items())]; T.update({(scope, k): v for k, v in G[key, tr].items()})
    P("=== totals ==="); [P(f"  {'trained' if k[0] else 'not trained'} | {k[1]}: {v}") for k, v in sorted(T.items(), key=str)]
    P(f"sha256 {hout.hexdigest()} rows {n}")
