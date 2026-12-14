#!/usr/bin/env python3
"""Decides whether the full run may start after the smoke test (standard library only, read-only).
usage: gate_smoke.py <output dir> <logs dir> <name prefix, e.g. streamoda_smoke_learned>
Requires, for the real-time and the forward group: the run finished, no error line, no failed model call, the
weights were verified with the output head NOT tied to the word embeddings; in the real-time group the model must
also have answered at least once."""
import json, os, sys

out, logs, prefix = sys.argv[1:4]
bad = []
for group in ("realtime", "forward"):
    d = f"{out}/{prefix}_{group}"
    done = f"{d}/EVALUATION_COMPLETE.json"
    if not os.path.exists(done):
        bad.append(f"{group}: not complete"); continue
    c = json.load(open(done))
    print(group, json.dumps(c)[:500])
    if c.get("error_lines"): bad.append(f"{group}: {c['error_lines']} error lines {c.get('first_errors')}")
    if os.path.exists(f"{d}/generation_errors.log"): bad.append(f"{group}: failed model calls")
    kinds = c.get("turn_kinds") or {}
    if group == "realtime" and not kinds.get("answer"): bad.append(f"{group}: the model never answered ({kinds})")
    if not c.get("encoding_selfchecks_passed"): bad.append(f"{group}: no encoding self-check ran")
    log = open(f"{logs}/{prefix}_{group}.log", errors="replace").read()
    line = next((l for l in log.splitlines() if "[streamoda] weights verified" in l), None)
    print("  ", (line or "NO 'weights verified' LINE")[:260])
    if line is None or "tied to the word embeddings: False" not in line:
        bad.append(f"{group}: weights not verified with an untied output head")
if bad:
    print("SMOKE GATE FAILED:", "; ".join(bad)); sys.exit(1)
print("SMOKE GATE PASSED")
