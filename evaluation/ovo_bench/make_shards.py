#!/usr/bin/env python3
"""Writes annotation subsets of scope.json (standard library only; scope.json is only read).
usage: make_shards.py <scope.json> <out dir> <number of shards>
  smoke.json                  the first two episodes of each of the 9 tasks (18 episodes)
  scope_shard<i>of<n>.json    every episode exactly once; within each task, episode k goes to shard k % n"""
import collections, json, os, sys

scope_path, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
scope = json.load(open(scope_path))
os.makedirs(out, exist_ok=True)
by_task = collections.defaultdict(list)
for x in scope:
    by_task[x["task"]].append(x)


def write(name, rows):
    path = os.path.join(out, name)
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    json.dump(rows, open(path, "w"))
    c = collections.Counter(x["task"] for x in rows)
    sub = sum(len(x.get("test_info", [])) for x in rows)
    print(f"{name}: {len(rows)} episodes {dict(c)}; forward subtests {sub}")


write("smoke.json", [x for task in by_task for x in by_task[task][:2]])
shards = [[] for _ in range(n)]
for task, rows in by_task.items():
    for k, x in enumerate(rows):
        shards[k % n].append(x)
seen = collections.Counter()
for i, rows in enumerate(shards):
    write(f"scope_shard{i}of{n}.json", rows)
    seen.update((x["task"], x["id"]) for x in rows)
assert len(seen) == len(scope) and set(seen.values()) == {1}, "shards do not partition the scope"
print(f"shards partition the scope: {len(seen)} episodes, each exactly once")
