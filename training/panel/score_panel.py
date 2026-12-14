#!/usr/bin/env python3
"""Scores the traces written by eval_panel.py.  Pure standard library; run with python3 -I.

usage: score_panel.py <eval_dir> <label>      (reads <eval_dir>/traces.shard*.jsonl)

Definitions (seconds are whole seconds T; the event span [s, e] covers seconds floor(s) .. ceil(e)-1):
  T+1 HIGH        second T+1 was actually sampled with 3 frames (set by the sensing token on the
                  last frame of second T)
  second level    every second T whose successor was observed, classed by what T+1 is:
                    ongoing   question already asked and floor(s) <= T+1 <= ceil(e)-1
                    ended     T+1 >= ceil(e)+1 (one second of margin after the span end)
                    idle      NExT-GQA: T+1 is before the question second;
                              TACoS:    question pending, T+1 <= floor(s)-2 (event not started)
  answer level    every assistant turn that opens with <|start|>, in second T:
                    continuing  answer time >= s-1 and T+1 <= ceil(e)-1 (the labels' rule for staying HIGH)
                    ended       T+1 >= ceil(e)
                    early       answer time < s-1
"""
import collections, glob, json, math, os, re, statistics, sys


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return [w for w in s.split() if w not in ("a", "an", "the")]


def f1(pred, ref):
    p, r = norm(pred), norm(ref)
    if not p or not r:
        return 0.0
    common = sum((collections.Counter(p) & collections.Counter(r)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


def frac(c):
    return f"{c[0]}/{c[1]}" + (f" ({100 * c[0] / c[1]:.0f}%)" if c[1] else "")


def score(traces):
    out = {}
    for source in sorted({t["source"] for t in traces}):
        items = [t for t in traces if t["source"] == source]
        sec = {k: [0, 0] for k in ("ongoing", "ended", "idle", "all")}
        ans = {k: [0, 0] for k in ("continuing", "ended", "early")}
        first = {k: [0, 0] for k in ("continuing", "ended", "early")}
        kinds = collections.Counter(); senses = collections.Counter()
        frames = seconds = low_frames = high_frames = 0
        ties = free_sense = 0
        margins = []
        per_item = []
        for it in items:
            s, e = it["span"]; S0, E1 = math.floor(s), math.ceil(e)
            q = math.floor(it["question_time"])
            by_sec = collections.OrderedDict()
            for t in it["turns"]:
                by_sec.setdefault(t["second"], []).append(t)
                kinds[t["kind"]] += 1; senses[t["sense"]] += 1
                ties += t["hi_minus_lo"] == 0.0; free_sense += bool(t["free_top_is_sense"])
                margins.append(t["hi_minus_lo"])
            stop = it.get("stopped_at_context_limit")
            if stop:
                # the second in which the 22,000-token limit was reached is incomplete: leave it out
                by_sec.pop(stop["second"], None)
            secs = list(by_sec)
            frames += sum(len(v) for v in by_sec.values()); seconds += len(secs)
            low_frames += len(secs); high_frames += max(0, 3 * len(secs) - 2)
            nxt = {}
            for T in secs:
                if T + 1 in by_sec:
                    nxt[T] = len(by_sec[T + 1]) == 3
                    assert nxt[T] == (by_sec[T][-1]["sense"] == "hi"), (it["id"], T)
            for T, h in nxt.items():
                sec["all"][0] += h; sec["all"][1] += 1
                if T >= q and S0 <= T + 1 <= E1 - 1:
                    k = "ongoing"
                elif T + 1 >= E1 + 1:
                    k = "ended"
                elif (source == "NExT-GQA" and T + 1 < q) or (source != "NExT-GQA" and T + 1 <= S0 - 2):
                    k = "idle"
                else:
                    continue
                sec[k][0] += h; sec[k][1] += 1
            answers = [t for t in it["turns"] if t["kind"] == "answer" and t["ts"] >= it["question_time"]]
            seen_first = False
            for t in answers:
                T = t["second"]
                if T not in nxt:
                    continue
                if t["ts"] < s - 1:
                    k = "early"
                elif T + 1 <= E1 - 1:
                    k = "continuing"
                else:
                    k = "ended"
                ans[k][0] += nxt[T]; ans[k][1] += 1
                if not seen_first:
                    first[k][0] += nxt[T]; first[k][1] += 1; seen_first = True
            ref = it.get("reference") or it.get("event") or ""
            a0 = answers[0] if answers else None
            per_item.append({
                "id": it["id"], "frames": sum(len(v) for v in by_sec.values()), "seconds": len(secs),
                "high_seconds": sum(1 for T in secs if len(by_sec[T]) == 3),
                "answers": len(answers), "other_turns": sum(1 for t in it["turns"] if t["kind"] == "other"),
                "first_answer_ts": a0["ts"] if a0 else None, "first_answer": a0["text"] if a0 else None,
                "reference": ref, "question_time": it["question_time"], "span": it["span"],
                "exact": bool(a0) and norm(a0["text"]) == norm(ref), "f1": f1(a0["text"], ref) if a0 else 0.0,
                "delay_from_question": round(a0["ts"] - it["question_time"], 1) if a0 else None,
                "offset_from_span_end": round(a0["ts"] - e, 1) if a0 else None,
                "in_window": bool(a0) and (s - 1 <= a0["ts"] <= e + 3),
                "stopped_at_context_limit": it.get("stopped_at_context_limit")})
        answered = [p for p in per_item if p["answers"]]
        n = len(per_item)
        out[source] = {
            "items": n,
            "t1_high_second_level": sec, "t1_high_answer_level_all_answers": ans,
            "t1_high_answer_level_first_answer": first,
            "answered_items": [len(answered), n],
            "answers_total": sum(p["answers"] for p in per_item),
            "exact_match": [sum(p["exact"] for p in per_item), n],
            "token_f1_mean_over_all_items": round(sum(p["f1"] for p in per_item) / n, 3) if n else None,
            "first_answer_in_window_s-1_to_e+3": [sum(p["in_window"] for p in per_item), n],
            "median_delay_from_question_s": statistics.median([p["delay_from_question"] for p in answered]) if answered else None,
            "median_offset_from_span_end_s": statistics.median([p["offset_from_span_end"] for p in answered]) if answered else None,
            "frames_consumed": frames, "seconds_observed": seconds,
            "frames_if_always_low": low_frames, "frames_if_always_high": high_frames,
            "turn_kinds": dict(kinds), "sense_tokens": dict(senses),
            "sense_ties_hi_equals_lo": ties, "unconstrained_top_token_is_sense": [free_sense, frames],
            "mean_abs_hi_minus_lo": round(sum(abs(m) for m in margins) / len(margins), 3) if margins else None,
            "items_stopped_at_context_limit": sum(1 for p in per_item if p["stopped_at_context_limit"]),
            "per_item": per_item}
    return out


def flags(summary, step_zero):
    fl = []
    for source, r in summary.items():
        h, d = r["t1_high_second_level"]["all"]
        if d and (h == 0 or h == d):
            fl.append(f"{source}: HIGH/LOW COLLAPSE, T+1 HIGH on {h}/{d} seconds")
        elif d and (h / d <= 0.02 or h / d >= 0.98):
            fl.append(f"{source}: near collapse, T+1 HIGH on {h}/{d} seconds")
        turns = sum(r["turn_kinds"].values())
        other = r["turn_kinds"].get("other", 0)
        if turns and other / turns > 0.05:
            fl.append(f"{source}: {other}/{turns} turns are neither <|silence|> nor <|start|>")
        if not step_zero and r["answered_items"][0] == 0:
            fl.append(f"{source}: no item answered")
    return fl


def text(label, summary, fl, meta):
    L = [f"Held-out panel evaluation: {label}", f"weights: {meta.get('weights') or meta.get('model')}",
         f"panel sha256: {meta.get('panel_sha256', '')[:16]}", ""]
    for source, r in summary.items():
        s, a, f = r["t1_high_second_level"], r["t1_high_answer_level_all_answers"], r["t1_high_answer_level_first_answer"]
        L += [f"== {source} ({r['items']} clips) ==",
              f"T+1 HIGH, seconds while the event is ongoing : {frac(s['ongoing'])}",
              f"T+1 HIGH, seconds after the event ended     : {frac(s['ended'])}",
              f"T+1 HIGH, idle seconds (control)            : {frac(s['idle'])}",
              f"T+1 HIGH, all seconds                       : {frac(s['all'])}",
              f"T+1 HIGH after an answer, event continuing  : {frac(a['continuing'])}   first answer only: {frac(f['continuing'])}",
              f"T+1 HIGH after an answer, event ended       : {frac(a['ended'])}   first answer only: {frac(f['ended'])}",
              f"T+1 HIGH after an answer given early        : {frac(a['early'])}   first answer only: {frac(f['early'])}",
              f"clips answered: {frac(r['answered_items'])}; answers in total {r['answers_total']}",
              f"first answer: exact match {frac(r['exact_match'])}, token F1 {r['token_f1_mean_over_all_items']} (all clips), "
              f"in the window s-1..e+3 {frac(r['first_answer_in_window_s-1_to_e+3'])}",
              f"first answer timing: median {r['median_delay_from_question_s']} s after the question, "
              f"median {r['median_offset_from_span_end_s']} s relative to the span end",
              f"frames consumed {r['frames_consumed']} over {r['seconds_observed']} s "
              f"(always LOW {r['frames_if_always_low']}, always HIGH {r['frames_if_always_high']})",
              f"turns: {r['turn_kinds']}; sensing tokens {r['sense_tokens']}; HI=LO ties {r['sense_ties_hi_equals_lo']}; "
              f"free top token is a sensing token {frac(r['unconstrained_top_token_is_sense'])}; "
              f"clips stopped at the 22,000-token limit {r['items_stopped_at_context_limit']}", ""]
    L += ["FLAGS: " + ("none" if not fl else "")] + [f"  - {x}" for x in fl]
    return "\n".join(L) + "\n"


def main():
    d, label = sys.argv[1], sys.argv[2]
    traces, meta = [], {}
    for p in sorted(glob.glob(os.path.join(d, "traces.shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if "meta" in r:
                meta = r["meta"]
            else:
                traces.append(r)
    assert len({t["id"] for t in traces}) == len(traces), "duplicate items"
    summary = score(traces)
    fl = flags(summary, step_zero=label.endswith("step_0"))
    json.dump({"label": label, "meta": meta, "items": len(traces), "flags": fl, "summary": summary},
              open(os.path.join(d, "summary.json"), "w"), indent=1)
    t = text(label, summary, fl, meta)
    open(os.path.join(d, "summary.txt"), "w").write(t)
    print(t, end="")
    print(f"items scored: {len(traces)}")


if __name__ == "__main__":
    main()
