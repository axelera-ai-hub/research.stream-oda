#!/usr/bin/env python3
"""Timestamp-aware Qwen video preprocessor for StreamoAdaptive 2.0.

The training JSONL stores one source video path in ``videos`` and one native
Qwen video placeholder per streaming timestamp:

    <12.0 seconds><|vision_start|><|video_pad|><|vision_end|>

Swift's generic messages preprocessor treats that as a normal multi-video row,
which is wrong for this dataset.  This preprocessor resolves each timestamp to
one frame from the 3fps compact cache/source video, replaces the Qwen video
placeholder with Swift's image token, and emits an ``images`` list aligned with
the per-turn placeholders.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from swift.llm.dataset.preprocessor.streaming_video import (
    IMAGE_TOKEN,
    STREAM_TOKEN,
    StreamingVideoPreprocessor,
    logger,
)


QWEN_VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
VIDEO_TOKEN = "<video>"
QWEN3_TIMESTAMP_RE = re.compile(r"<\s*(?P<ts>\d+(?:\.\d+)?)\s+seconds\s*>", re.IGNORECASE)
LEGACY_INTERVAL_RE = re.compile(
    r"<\s*(?P<start>\d+(?:\.\d+)?)s\s*-\s*(?P<end>\d+(?:\.\d+)?)s\s*>",
    re.IGNORECASE,
)


@dataclass
class FrameRequest:
    message_index: int
    timestamp: float
    placeholder_count: int


class AdaptiveQwenTimestampPreprocessor(StreamingVideoPreprocessor):
    """Select frames by timestamp for native-Qwen streaming rows."""

    def __init__(self, *args, media_mode: str = "image_frames", **kwargs):
        super().__init__(*args, **kwargs)
        if media_mode not in {"image_frames", "video_frames"}:
            raise ValueError(
                f"Unsupported media_mode={media_mode!r}; expected 'image_frames' or 'video_frames'."
            )
        self.media_mode = media_mode
        self.max_visual_requests = self._read_optional_int_env(
            "STREAMOADAPTIVE2_MAX_VISUAL_REQUESTS", 256
        )
        self.max_messages = self._read_optional_int_env("STREAMOADAPTIVE2_MAX_MESSAGES", 520)
        self.max_content_chars = self._read_optional_int_env(
            "STREAMOADAPTIVE2_MAX_CONTENT_CHARS", 200000
        )

    @staticmethod
    def _read_optional_int_env(name: str, default: Optional[int]) -> Optional[int]:
        raw_value = os.environ.get(name, "").strip()
        if not raw_value:
            return default
        if raw_value.lower() in {"0", "none", "null", "false"}:
            return None
        value = int(raw_value)
        if value <= 0:
            return None
        return value

    def _has_visual_placeholder(self, row: Dict[str, Any]) -> bool:
        for msg in row.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, str) and (QWEN_VIDEO_PLACEHOLDER in content or STREAM_TOKEN in content):
                return True
        return False

    @staticmethod
    def _extract_timestamp(content: str) -> Optional[float]:
        qwen_match = QWEN3_TIMESTAMP_RE.search(content or "")
        if qwen_match:
            return float(qwen_match.group("ts"))
        legacy_match = LEGACY_INTERVAL_RE.search(content or "")
        if legacy_match:
            return float(legacy_match.group("start"))
        return None

    def _extract_frame_requests(self, messages: List[Dict[str, Any]]) -> List[FrameRequest]:
        requests: List[FrameRequest] = []
        for idx, msg in enumerate(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue
            placeholder_count = content.count(QWEN_VIDEO_PLACEHOLDER) + content.count(STREAM_TOKEN)
            if placeholder_count <= 0:
                continue
            timestamp = self._extract_timestamp(content)
            if timestamp is None:
                raise ValueError(f"Missing supported timestamp in user message {idx}: {content!r}")
            requests.append(FrameRequest(idx, timestamp, placeholder_count))
        return requests

    def _timestamp_to_frame_index(self, seconds: float) -> int:
        if self.fps <= 0:
            return max(0, int(round(seconds)))
        return max(0, int(round(seconds * self.fps)))

    def _select_requested_frames(
        self,
        frame_paths: List[Union[str, Image.Image]],
        requests: List[FrameRequest],
        video_path: str,
    ) -> Optional[List[Union[str, Image.Image]]]:
        if not frame_paths:
            return None

        selected: List[Union[str, Image.Image]] = []
        last_index = len(frame_paths) - 1
        for request in requests:
            target_index = self._timestamp_to_frame_index(request.timestamp)
            if target_index > last_index:
                overflow = target_index - last_index
                if overflow > self.frame_tolerance:
                    logger.warning(
                        f"Requested frame index {target_index} for {video_path} from "
                        f"t={request.timestamp:.2f}s, but only {len(frame_paths)} frames exist. "
                        f"Overflow {overflow} exceeds tolerance {self.frame_tolerance}; discarding sample."
                    )
                    return None
                target_index = last_index

            for _ in range(request.placeholder_count):
                selected.append(frame_paths[target_index])

        return selected

    def _replace_placeholders(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        replacement = IMAGE_TOKEN if self.media_mode == "image_frames" else VIDEO_TOKEN
        new_messages: List[Dict[str, Any]] = []
        for msg in messages:
            new_msg = dict(msg)
            content = new_msg.get("content", "")
            if isinstance(content, str):
                content = content.replace(QWEN_VIDEO_PLACEHOLDER, replacement)
                content = content.replace(STREAM_TOKEN, replacement)
                new_msg["content"] = content
            new_messages.append(new_msg)
        return new_messages

    def _build_media_payload(
        self,
        selected_frames: List[Union[str, Image.Image]],
    ) -> Dict[str, Any]:
        if self.media_mode == "image_frames":
            return {"images": selected_frames}

        # Swift's Qwen2.5-VL video path accepts `<video>` tags and a `videos`
        # list.  qwen_vl_utils.fetch_video can consume a list of frames for
        # each video item, so every streaming timestamp becomes a one-frame
        # video clip.  This mode is heavier and should normally be used with
        # STREAMING_VIDEO_LAZY_FRAMES=0 so the selected frames are PIL Images.
        return {"videos": [[frame] for frame in selected_frames]}

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            if not self._has_visual_placeholder(row):
                return row

            messages = row.get("messages", [])
            if self.max_messages is not None and len(messages) > self.max_messages:
                logger.warning(
                    f"Skipping oversized StreamoAdaptive row sample_id={row.get('sample_id')} "
                    f"source={row.get('source')} task={row.get('task_type')}: "
                    f"messages={len(messages)} exceeds {self.max_messages}."
                )
                return None

            if self.max_content_chars is not None:
                content_chars = sum(
                    len(msg.get("content", ""))
                    for msg in messages
                    if isinstance(msg, dict) and isinstance(msg.get("content", ""), str)
                )
                if content_chars > self.max_content_chars:
                    logger.warning(
                        f"Skipping oversized StreamoAdaptive row sample_id={row.get('sample_id')} "
                        f"source={row.get('source')} task={row.get('task_type')}: "
                        f"content_chars={content_chars} exceeds {self.max_content_chars}."
                    )
                    return None

            video_path = self._get_video_path(row)
            if not video_path:
                logger.warning("No video path found in row")
                return None

            resolved_video_path = self._resolve_video_path(video_path)
            if resolved_video_path is None:
                logger.warning(f"Video not found and no compact cache available: {video_path}")
                return None
            video_path = resolved_video_path

            requests = self._extract_frame_requests(messages)
            if not requests:
                logger.warning(f"No timestamped visual requests parsed for {video_path}")
                return None

            timestamp_offset = float(row.get("stream_timestamp_offset_second") or 0.0)
            if timestamp_offset:
                requests = [
                    FrameRequest(
                        request.message_index,
                        request.timestamp + timestamp_offset,
                        request.placeholder_count,
                    )
                    for request in requests
                ]

            expected_count = sum(request.placeholder_count for request in requests)
            if self.max_visual_requests is not None and expected_count > self.max_visual_requests:
                logger.warning(
                    f"Skipping oversized StreamoAdaptive row sample_id={row.get('sample_id')} "
                    f"source={row.get('source')} task={row.get('task_type')}: "
                    f"visual_requests={expected_count} exceeds {self.max_visual_requests}."
                )
                return None

            frame_paths = self.frame_extractor.extract(video_path)
            if not frame_paths:
                logger.warning(f"No frames extracted from {video_path}")
                return None

            selected_frames = self._select_requested_frames(frame_paths, requests, video_path)
            if selected_frames is None:
                return None
            if len(selected_frames) != expected_count:
                logger.warning(
                    f"Selected {len(selected_frames)} frames for {video_path}, expected {expected_count}; "
                    "discarding sample."
                )
                return None

            result = {"messages": self._replace_placeholders(messages)}
            result.update(self._build_media_payload(selected_frames))
            for key, value in row.items():
                if key not in ("messages", "videos", "video", "video_path", "images"):
                    result[key] = value
            result["streamoadaptive2_media_mode"] = self.media_mode
            return result
        except Exception as exc:
            logger.warning(f"Failed to preprocess StreamoAdaptive timestamp row: {exc}")
            return None
