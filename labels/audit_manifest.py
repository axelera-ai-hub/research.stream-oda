"""Read-only structural and schedule audit of a label file."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

TS = re.compile(r'<\s*(\d+(?:\.\d+)?)\s+seconds\s*>')
SENSE = re.compile(r'<\|sense_(hi|lo)\|>')
TAG = re.compile(r'<\|(silence|start|append|carry)\|>')


def analyze(row, details=None):
    counts = Counter(rows=1)
    events = []
    pending = None
    messages = row.get('messages', [])
    counts['messages'] = len(messages)
    counts['over_520_messages'] = int(len(messages) > 520)
    counts['over_200000_chars'] = int(sum(len(m.get('content', '')) for m in messages) > 200000)
    for i, m in enumerate(messages):
        text = m.get('content', '')
        if m['role'] == 'user':
            ts = TS.findall(text)
            visual = '<|video_pad|>' in text or '<image>' in text or '<stream>' in text
            if visual:
                counts['visual_turns'] += 1
                if len(ts) != 1:
                    counts['visual_timestamp_invalid'] += 1
            pending = float(ts[0]) if len(ts) == 1 else None
        elif m['role'] == 'assistant':
            counts['assistant_turns'] += 1
            senses = SENSE.findall(text)
            tags = TAG.findall(text)
            if len(senses) != 1:
                counts['assistant_sense_count_invalid'] += 1
            if not SENSE.match(text):
                counts['sense_not_prefix'] += 1
            if not tags:
                counts['no_discourse_tag'] += 1  # Expected for labels without discourse tags.
            if 'silence' in tags and TAG.sub('', SENSE.sub('', text)).strip():
                counts['silence_with_text'] += 1
            if tags.count('silence') > 1 or ('silence' in tags and len(tags) > 1):
                counts['conflicting_discourse_tags'] += 1
            if pending is None:
                counts['assistant_without_timestamp'] += 1
            elif len(senses) == 1:
                events.append((pending, senses[0], i))
                counts['sense_' + senses[0]] += 1
            pending = None
    counts['over_256_visual_turns'] = int(counts['visual_turns'] > 256)
    for a, b in zip(events, events[1:]):
        counts['non_increasing_timestamp'] += int(b[0] <= a[0])
    groups = defaultdict(list)
    for t, s, i in events:
        groups[math.floor(t + 1e-6)].append((t, s, i))
        counts['off_grid_timestamp'] += int(round((t % 1), 3) not in (0., .3, .7))
    seconds = sorted(groups)
    counts['represented_seconds'] = len(seconds)
    counts['nonfinal_sense_tokens'] = len(events) - len(seconds)
    for k, sec in enumerate(seconds):
        current = groups[sec]
        counts['mixed_senses_in_second'] += int(len({e[1] for e in current}) > 1)
        if k + 1 >= len(seconds):
            continue
        nxt = seconds[k + 1]
        if nxt != sec + 1:
            counts['gap_between_seconds'] += 1
            continue
        # Exclude the terminal second because it can be clipped by chunk/video end.
        if k + 1 == len(seconds) - 1:
            counts['terminal_transition_excluded'] += 1
            continue
        expected = [0., .3, .7] if current[-1][1] == 'hi' else [0.]
        actual = [round(e[0] - nxt, 1) for e in groups[nxt]]
        counts['interior_transitions_tested'] += 1
        if actual != expected:
            counts['interior_schedule_mismatch'] += 1
            counts['mismatch_after_' + current[-1][1]] += 1
            if details is not None and len(details) < 2:
                details.append(dict(second=sec, final_sense=current[-1][1], expected_next_slots=expected,
                                    actual_next_slots=actual, final_assistant_message=current[-1][2],
                                    messages=messages[max(0, current[-1][2] - 1):groups[nxt][-1][2] + 1]))
    counts['rows_with_schedule_mismatch'] = int(counts['interior_schedule_mismatch'] > 0)
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest')
    p.add_argument('output')
    a = p.parse_args()
    total, sources = Counter(), defaultdict(Counter)
    examples = defaultdict(list)
    digest = hashlib.sha256()
    seen = set()
    for n, raw in enumerate(open(a.manifest, 'rb'), 1):
        digest.update(raw)
        row = json.loads(raw)
        details = []
        stats = analyze(row, details)
        source = str(row.get('source', 'unknown'))
        key = (source, str(row.get('sample_id')), str(row.get('chunk_index', row.get('chunk_idx', ''))))
        # This is diagnostic only: multi-chunk IDs need not be unique.
        total['repeated_source_id_chunk_key'] += int(key in seen)
        seen.add(key)
        total.update(stats)
        sources[source].update(stats)
        for issue in ('interior_schedule_mismatch', 'non_increasing_timestamp', 'silence_with_text',
                      'assistant_sense_count_invalid', 'conflicting_discourse_tags', 'off_grid_timestamp'):
            if stats[issue] and len(examples[issue]) < 8:
                examples[issue].append(dict(line=n, sample_id=row.get('sample_id'), source=source,
                                            count=stats[issue], messages=row['messages'][:8],
                                            transitions=details if issue == 'interior_schedule_mismatch' else []))
        if n % 50000 == 0:
            print(f'Audited {n} rows', flush=True)
    result = dict(manifest=a.manifest, sha256=digest.hexdigest(), total=dict(total),
                  by_source={k: dict(v) for k, v in sources.items()}, examples=dict(examples),
                  scope='Schedule flags require provenance review; no automatic relabeling.')
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['total'], indent=2))


if __name__ == '__main__':
    main()
