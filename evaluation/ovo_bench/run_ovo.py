"""OVO-Bench driver for the StreamODA Qwen3.5 checkpoints.

Runs the base evaluator (algorithm/inference, seen here as root/streamoadaptive2.0/evaluation/ovo_bench) with:
  - the model class EvalStreamODA (ovo_adapter.py): trainer-exact encoding, the trained answer format;
  - one context setting: the last 60 records under a 22,000-token cap;
  - a resumable output folder: the evaluator saves after every episode and resumes from that file, so a run that is
    interrupted continues where it stopped;
  - the frame cache on the node's local disk; the adapter's per-frame cache is released with it;
  - the media manifest root/media_manifest.json;
  - lines such as "Error on ..." do not abort at the end; they are counted in EVALUATION_COMPLETE.json; but a
    failing model call is logged in generation_errors.log and the third one stops the process (exit 13);
  - the annotation may be a shard of scope.json; coverage is checked against that shard.
Tasks per group, the runner's arguments, the always-HIGH control through OVO_STREAMO_FORCE_SENSE and the audit of
every generation call are those of the base evaluator.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys, time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--annotation', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--group', choices=['realtime', 'forward'], required=True)
    p.add_argument('--policy', choices=['learned', 'always_hi', 'rate_hi', 'rate_lo'], required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--checkpoint', type=Path, required=True, help='checkpoint folder (for the record)')
    p.add_argument('--frame-cache', type=Path, required=True)
    a = p.parse_args(); root = a.root.resolve()
    frame_cache = a.frame_cache / a.name
    frame_cache.mkdir(parents=True, exist_ok=True)
    env = {'STREAMINGVLM_ROOT': str(root), 'CUDA_VISIBLE_DEVICES': str(a.gpu),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'OVO_STREAMO_KV_CACHE': '0',
           'OVO_STREAMO_FRAME_CACHE_DIR': str(frame_cache)}
    os.environ.update(env)
    # always_hi: the HIGH token and the HIGH frame rate are both forced.
    # rate_hi / rate_lo: only the frame rate is forced, the model writes its own sensing token.
    force = {'always_hi': 'hi', 'rate_hi': 'hi', 'rate_lo': 'low'}.get(a.policy)
    if force: os.environ['OVO_STREAMO_FORCE_SENSE'] = force
    else: os.environ.pop('OVO_STREAMO_FORCE_SENSE', None)
    if a.policy in ('rate_hi', 'rate_lo'): os.environ['STREAMODA_RATE_ONLY'] = '1'
    else: os.environ.pop('STREAMODA_RATE_ONLY', None)
    for key in ['OVO_STREAMO_FORCE_FINAL_CHOICE_ON_TIMEOUT', 'OVO_STREAMO_ORACLE_EVENT_CONTROL', 'OVO_STREAMO_RANDOM_SEED', 'OVO_STREAMO_SENSING_POLICY']:
        os.environ.pop(key, None)
    evalroot = root / 'streamoadaptive2.0/evaluation/ovo_bench'
    sys.path.insert(0, str(evalroot)); sys.path.insert(0, str(evalroot / 'models'))
    import ovo_adapter
    from models import StreamoAdaptive2Qwen25 as adapter
    from models import StreamoQwen35 as base
    cls = ovo_adapter.EvalStreamODA
    adapter.EvalStreamoAdaptive2Qwen25 = cls          # the runner imports the class by this name

    def with_frame_cleanup(original):
        def wrapped(self, *args, **kwargs):
            self._frame_cache_depth = getattr(self, '_frame_cache_depth', 0) + 1
            try: return original(self, *args, **kwargs)
            finally:
                self._frame_cache_depth -= 1
                if self._frame_cache_depth == 0:
                    for file in frame_cache.glob('*.jpg'): file.unlink()
                    self.enc.release_frames()
        return wrapped
    for method in ['inference', '_inference_crr_sequential', '_inference_rec_sequential']:
        setattr(cls, method, with_frame_cleanup(getattr(cls, method)))
    manifest_path = root / 'media_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    chunkroot = root / 'archive/OVO-Bench/data/chunked_videos'
    original_meta = base.get_video_meta

    def video_meta(path):
        path = Path(path)
        cached = manifest['rtp_chunk_metadata'].get(path.name) if path.parent == chunkroot else None
        if path.exists():
            actual = original_meta(str(path))
            if cached is not None and tuple(cached) != tuple(actual):
                raise RuntimeError(f'Video metadata changed: {path}')
            return actual
        if cached is not None: return tuple(cached)
        return original_meta(str(path))
    base.get_video_meta = video_meta
    original_boundaries = base.rec_chunk_file_boundaries

    def boundaries(path):
        path = Path(path)
        cached = manifest['rec_chunk_boundaries'].get(path.name) if path.parent == chunkroot else None
        if cached is None: return original_boundaries(str(path))
        return [{**{k: v for k, v in row.items() if k != 'basename'}, 'path': str(chunkroot / row['basename'])} for row in cached]
    base.rec_chunk_file_boundaries = boundaries
    original_window = cls._build_window_messages

    def build_window(self, records, question):
        messages = original_window(self, records, question)
        count = sum(m['role'] == 'user' for m in messages)
        window = records[-count:] if count else []
        self._audit_window = dict(current_ts=records[-1]['ts'] if records else None,
            first_ts=window[0]['ts'] if window else None, last_ts=window[-1]['ts'] if window else None,
            retained_frames=len(window), available_frames=len(records),
            retained_span_seconds=float(window[-1]['ts']) - float(window[0]['ts']) if window else 0)
        return messages
    cls._build_window_messages = build_window
    out = root / 'streamoadaptive2.0/output' / a.name
    out.mkdir(parents=True, exist_ok=True)
    audit = (out / 'context_audit.jsonl').open('a', buffering=1)
    original_generate = cls._generate_turn
    failures = {'n': 0}

    def generate(self, *args, **kwargs):
        import torch
        torch.cuda.synchronize(); start = time.perf_counter()
        try:
            value = original_generate(self, *args, **kwargs)
        except Exception:
            # The base evaluator turns any error inside a question into an empty answer. A model call that fails
            # is not a media problem: record it, and stop the whole process at the third one (a
            # kernel-compilation error would otherwise turn every answer into an empty one).
            import traceback
            failures['n'] += 1
            with (out / 'generation_errors.log').open('a') as f:
                f.write(f"--- {time.strftime('%FT%TZ', time.gmtime())} failure {failures['n']}\n{traceback.format_exc()}\n")
            if failures['n'] >= 3:
                print('[streamoda] THREE MODEL CALLS FAILED: stopping (see generation_errors.log)', flush=True)
                audit.close(); os._exit(13)
            raise
        torch.cuda.synchronize()
        row = {**getattr(self, '_audit_window', {}), 'input_tokens': self._audit_input_tokens,
               'generate_call_wall_seconds': time.perf_counter() - start, 'policy': a.policy,
               'generated': value, 'kind': self._last_decode_debug.get('kind'),
               'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
        audit.write(json.dumps(row) + '\n'); return value
    cls._generate_turn = generate
    here = Path(__file__).resolve().parent
    config = dict(policy=a.policy, context='records60', gpu=a.gpu, group=a.group, checkpoint=str(a.checkpoint),
        model_dir=os.environ['STREAMODA_MODEL_DIR'], weights=os.environ['STREAMODA_WEIGHTS'],
        weights_sha256=os.environ.get('STREAMODA_WEIGHTS_SHA256'), annotation=str(a.annotation), token_budget=22000,
        metadata_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), started_utc=time.strftime('%FT%TZ', time.gmtime()))
    source_files = [evalroot / 'run_ovobench.py', evalroot / 'constant.py',
                    *sorted((evalroot / 'models').glob('*.py')), *sorted((evalroot / 'utils').glob('*.py')),
                    Path(__file__).resolve(), here / 'ovo_adapter.py', Path(os.environ['STREAMODA_EVAL_PANEL'])]
    config['source_sha256'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    config['annotation_sha256'] = hashlib.sha256(a.annotation.read_bytes()).hexdigest()
    with (out / 'run.jsonl').open('a') as f: f.write(json.dumps(config) + '\n')
    runner = evalroot / 'run_ovobench.py'
    spec = importlib.util.spec_from_file_location('frozen_ovo_runner', runner)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    original_run_inference = module.run_inference
    holder = {}

    def run_inference(eval_args):                      # keep the run log of earlier attempts and the model's counters
        original_init = cls.__init__
        def init(self, *args, **kwargs):
            holder['model'] = self; original_init(self, *args, **kwargs)
        cls.__init__ = init
        return original_run_inference(eval_args)
    module.run_inference = run_inference
    if (out / 'run.log').exists():
        with (out / 'run.earlier.log').open('a') as f: f.write((out / 'run.log').read_text())
    tasks = ['STU', 'OJR', 'ATR', 'FPD', 'ACR', 'OCR'] if a.group == 'realtime' else ['CRR', 'SSR', 'REC']
    sys.argv = [str(runner), '--gpu', str(a.gpu), '--task', *tasks, '--all-ids',
        '--checkpoint', str(a.checkpoint), '--anno-path', str(a.annotation), '--run-name', a.name,
        '--window-max-records', '60', '--max-context-tokens', '22000',
        '--no-log-every-step', '--no-oracle-force-start-at-event-end']
    try: code = module.main()
    finally: audit.close()
    log = (out / 'run.log').read_text()
    if (out / 'run.earlier.log').exists(): log = (out / 'run.earlier.log').read_text() + log
    errors = [l for l in log.splitlines() if any(x in l for x in ['Error on ', 'Traceback', 'CUDA out of memory', 'recording null response', 'endpoint unavailable'])]
    if code: raise RuntimeError(f'Evaluation failed: code={code}')
    resultfiles = list((out / 'results').rglob('*.json'))
    assert len(resultfiles) == 1, resultfiles
    results = json.loads(resultfiles[0].read_text())
    expected = [x for x in json.loads(a.annotation.read_text()) if x['task'] in tasks]
    actual = results[a.group]
    assert sorted((x['task'], x['id']) for x in actual) == sorted((x['task'], x['id']) for x in expected), 'Episode coverage mismatch'
    if a.group == 'forward':
        byid = {(x['task'], x['id']): x for x in expected}
        for row in actual: assert len(row['test_info']) == len(byid[(row['task'], row['id'])]['test_info'])
    model = holder.get('model')
    (out / 'EVALUATION_COMPLETE.json').write_text(json.dumps(dict(episodes=len(actual), context='records60', policy=a.policy,
        group=a.group, error_lines=len(errors), first_errors=errors[:5],
        generation_calls=getattr(model, 'calls', None), encoding_selfchecks_passed=getattr(model, 'selfchecks', None),
        turn_kinds=getattr(model, 'kinds', None), finished_utc=time.strftime('%FT%TZ', time.gmtime())), indent=2) + '\n')
    return 0


if __name__ == '__main__': raise SystemExit(main())
