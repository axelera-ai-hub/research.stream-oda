#!/usr/bin/env python3
"""Swift dataset registration for StreamoAdaptive 2.0.

This file is intentionally self-contained inside streamoadaptive2.0/training.
It does not import anything from streamo-adaptive or archive.

Expected JSONL rows:
  {
    "dataset_format": "streamoadaptive2_qwen3_native_video_timestamp",
    "messages": [...],
    "videos": ["/path/to/video.mp4"],
    ...
  }

The dataset contains one native Qwen video placeholder per streaming timestamp,
but only one source video path in ``videos``.  The generic Swift messages/video
preprocessor cannot align those placeholders with frames.  We therefore use the
local timestamp-aware adaptive preprocessor, which selects the requested frame
for each timestamp and replaces each native Qwen placeholder with Swift's image
token before model templating.
"""

from __future__ import annotations

import os
from pathlib import Path

from swift.llm.dataset.register import DatasetMeta, register_dataset

from adaptive_qwen_preprocessor import AdaptiveQwenTimestampPreprocessor as ArchivedPreprocessor
from swift.llm.dataset.preprocessor.streaming_video import _source_paths_equivalent


class AdaptiveQwenTimestampPreprocessor(ArchivedPreprocessor):
    def preprocess(self, row):
        policy = os.environ.get('STREAMO_CACHE_IDENTITY', 'recorded_aliases')
        if policy not in {'strict_source', 'recorded_aliases'}:
            raise ValueError(f'Unknown cache identity policy: {policy}')
        if policy == 'strict_source':
            video = row['videos'][0]
            cache = getattr(self, '_identity_cache', None)
            if cache is None:
                cache = self._identity_cache = {}
            if video not in cache:
                cached = self.frame_extractor._get_compact_path(video)
                marker = Path(cached + '.done')
                metadata = dict(line.split('=', 1) for line in marker.read_text().splitlines() if '=' in line) if marker.exists() else {}
                stored = metadata.get('source_path')
                source_matches = bool(stored and _source_paths_equivalent(stored, video))
                try:
                    fps_matches = abs(float(metadata.get('extraction_fps', 'nan')) - self.fps) < 1e-9
                except ValueError:
                    fps_matches = False
                reason = 'unverified_cache_source_alias' if not source_matches else 'cache_extraction_fps_mismatch'
                cache[video] = (source_matches and fps_matches, cached, stored, reason)
            valid, cached, stored, reason = cache[video]
            if not valid:
                directory = Path(os.environ['STREAMO_FILTER_LOG_DIR'])
                directory.mkdir(parents=True, exist_ok=True)
                import json
                with (directory / f'identity_exclusions.{os.getpid()}.jsonl').open('a') as f:
                    f.write(json.dumps(dict(source=row.get('source'), sample_id=row.get('sample_id'),
                                           reason=reason, requested=video,
                                           cached=cached, stored_source=stored)) + '\n')
                return None
        result = super().preprocess(row)
        if result is not None:
            result['channel'] = f"{row.get('source')}:{row.get('sample_id')}"
        elif os.environ.get('STREAMO_FILTER_LOG_DIR'):
            directory = Path(os.environ['STREAMO_FILTER_LOG_DIR'])
            directory.mkdir(parents=True, exist_ok=True)
            import json
            with (directory / f'media_exclusions.{os.getpid()}.jsonl').open('a') as f:
                f.write(json.dumps(dict(source=row.get('source'), sample_id=row.get('sample_id'),
                                       reason='archived_media_preprocessor_returned_none')) + '\n')
        return result


THIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = THIS_DIR.parent
DEFAULT_DATASET = (
    PROJECT_DIR
    / "data"
    / "v1_recovered"
    / "train.streamoadaptive2.rules.final.fixed.plus_recovered_qa.plus_backward20k.jsonl"
)

DATASET_PATH = Path(os.environ.get("STREAMOADAPTIVE2_DATASET", str(DEFAULT_DATASET))).expanduser()
DATASET_NAME_RAW = os.environ.get("STREAMOADAPTIVE2_DATASET_NAME", "streamoadaptive2_native")
# The launcher may pass multiple dataset names to Swift. This registration file
# owns only the primary video manifest name; optional datasets register below.
DATASET_NAME = DATASET_NAME_RAW.split()[0]
FRAME_DIR = os.environ.get("STREAMING_VIDEO_FRAME_DIR", "compact_video_cache_3fps")
STREAMING_VIDEO_FPS = float(os.environ.get("STREAMING_VIDEO_FPS", "3.0"))
FRAME_TOLERANCE = int(os.environ.get("STREAMING_VIDEO_FRAME_TOLERANCE", "1"))
SAVE_FRAMES = os.environ.get("STREAMING_VIDEO_SAVE_FRAMES", "0").strip() == "1"
COMPACT_VIDEO = os.environ.get("STREAMING_VIDEO_COMPACT_VIDEO", "1").strip() == "1"
LAZY_FRAMES = os.environ.get("STREAMING_VIDEO_LAZY_FRAMES", "1").strip() == "1"
ENABLE_MEMORY_CACHE = os.environ.get("STREAMING_VIDEO_ENABLE_MEMORY_CACHE", "1").strip() == "1"
NUM_WORKERS = int(os.environ.get("STREAMING_VIDEO_NUM_WORKERS", "8"))
MAX_FRAMES_ENV = os.environ.get("STREAMING_VIDEO_MAX_FRAMES", "").strip()
MAX_FRAMES = int(MAX_FRAMES_ENV) if MAX_FRAMES_ENV else None
MEDIA_MODE = os.environ.get("STREAMOADAPTIVE2_MEDIA_MODE", "image_frames").strip()

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Missing StreamoAdaptive 2.0 dataset: {DATASET_PATH}\n"
        "Set STREAMOADAPTIVE2_DATASET or generate/copy the JSONL under streamoadaptive2.0/data/."
    )

register_dataset(
    DatasetMeta(
        dataset_path=str(DATASET_PATH),
        dataset_name=DATASET_NAME,
        preprocess_func=AdaptiveQwenTimestampPreprocessor(
            fps=STREAMING_VIDEO_FPS,
            max_frames=MAX_FRAMES,
            frame_output_dir=FRAME_DIR,
            save_frames=SAVE_FRAMES,
            compact_video=COMPACT_VIDEO,
            lazy_frames=LAZY_FRAMES,
            enable_memory_cache=ENABLE_MEMORY_CACHE,
            frame_tolerance=FRAME_TOLERANCE,
            num_workers=NUM_WORKERS,
            media_mode=MEDIA_MODE,
        ),
        tags=["streamoadaptive2", "qwen-timestamp-video", "streaming-video", "adaptive"],
        help="StreamoAdaptive 2.0 timestamped streaming video JSONL.",
        huge_dataset=True,
    ),
    exist_ok=True,
)

print(
    f"Registered {DATASET_NAME}: {DATASET_PATH} "
    f"fps={STREAMING_VIDEO_FPS} frame_dir={FRAME_DIR} "
    f"compact={COMPACT_VIDEO} lazy={LAZY_FRAMES} tolerance={FRAME_TOLERANCE} "
    f"media_mode={MEDIA_MODE}"
)


OCR_DATASET_RAW = os.environ.get("STREAMOADAPTIVE2_OCR_DATASET", "").strip()
if OCR_DATASET_RAW:
    OCR_DATASET_PATH = Path(OCR_DATASET_RAW).expanduser()
    OCR_DATASET_NAME = os.environ.get(
        "STREAMOADAPTIVE2_OCR_DATASET_NAME",
        f"{DATASET_NAME}_ocr",
    )
    if not OCR_DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing OCR dataset: {OCR_DATASET_PATH}")
    register_dataset(
        DatasetMeta(
            dataset_path=str(OCR_DATASET_PATH),
            dataset_name=OCR_DATASET_NAME,
            preprocess_func=AdaptiveQwenTimestampPreprocessor(
                fps=STREAMING_VIDEO_FPS,
                max_frames=MAX_FRAMES,
                frame_output_dir=FRAME_DIR,
                save_frames=SAVE_FRAMES,
                compact_video=COMPACT_VIDEO,
                lazy_frames=LAZY_FRAMES,
                enable_memory_cache=ENABLE_MEMORY_CACHE,
                frame_tolerance=FRAME_TOLERANCE,
                num_workers=NUM_WORKERS,
                media_mode=MEDIA_MODE,
            ),
            tags=["streamoadaptive2", "qwen-image-ocr", "ocr-qa", "adaptive"],
            help="StreamoAdaptive 2.0 OCR image QA JSONL.",
            huge_dataset=False,
        ),
        exist_ok=True,
    )
    print(f"Registered {OCR_DATASET_NAME}: {OCR_DATASET_PATH} ocr_image_qa=True")


EXTRA_DATASETS_RAW = os.environ.get("STREAMOADAPTIVE2_EXTRA_DATASETS", "").strip()
if EXTRA_DATASETS_RAW:
    extra_paths = [item for item in EXTRA_DATASETS_RAW.split(os.pathsep) if item.strip()]
    extra_names_raw = os.environ.get("STREAMOADAPTIVE2_EXTRA_DATASET_NAMES", "").strip()
    extra_names = [item for item in extra_names_raw.split() if item.strip()]
    for idx, extra_path_raw in enumerate(extra_paths):
        extra_path = Path(extra_path_raw).expanduser()
        extra_name = extra_names[idx] if idx < len(extra_names) else f"{DATASET_NAME}_extra_{idx}"
        if not extra_path.exists():
            raise FileNotFoundError(f"Missing extra dataset: {extra_path}")
        register_dataset(
            DatasetMeta(
                dataset_path=str(extra_path),
                dataset_name=extra_name,
                preprocess_func=AdaptiveQwenTimestampPreprocessor(
                    fps=STREAMING_VIDEO_FPS,
                    max_frames=MAX_FRAMES,
                    frame_output_dir=FRAME_DIR,
                    save_frames=SAVE_FRAMES,
                    compact_video=COMPACT_VIDEO,
                    lazy_frames=LAZY_FRAMES,
                    enable_memory_cache=ENABLE_MEMORY_CACHE,
                    frame_tolerance=FRAME_TOLERANCE,
                    num_workers=NUM_WORKERS,
                    media_mode=MEDIA_MODE,
                ),
                tags=["streamoadaptive2", "generated-weak-task", "adaptive"],
                help="Additional StreamoAdaptive 2.0 generated weak-task JSONL.",
                huge_dataset=False,
            ),
            exist_ok=True,
        )
        print(f"Registered extra dataset {extra_name}: {extra_path}")
