"""StreamoAdaptive 2.0 Qwen2.5-VL adapter for OVO-Bench.

This adapter keeps the OVO streaming loop but changes the rendered
conversation to match StreamoAdaptive 2.0 training:
- Qwen image-frame template
- no system prompt by default, matching the SFT launch
- <|sense_*|> plus either direct answer text or <|silence|>
- timestamp + visual marker before the query text
- token-budget sliding window instead of a fixed round count
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch

from . import StreamoQwen35 as base
from .StreamoQwen35QStart import EvalStreamoQwen35QStart


SENSE_HI = "<|sense_hi|>"
SENSE_LO = "<|sense_lo|>"
LEGACY_DISCOURSE_TOKENS = ("<|start|>", "<|append|>", "<|carry|>")
DISCOURSE_TOKENS = (*LEGACY_DISCOURSE_TOKENS, "<|silence|>")
ASSISTANT_PREFIX = "<|im_start|>assistant\n"

LEGACY_SYSTEM = (
    "You are a streaming video understanding assistant.\n"
    "You receive video chunks through the native Qwen video template. Each visual\n"
    "chunk is prefixed with an explicit timestamp such as <3.0 seconds>.\n\n"
    "At each timestamp/chunk you MUST emit:\n"
    "1. The active sensing token at every observed frame:\n"
    "   <|sense_hi|> = continue high observation rate for the next local interval\n"
    "   <|sense_lo|> = return to low observation rate after this frame\n\n"
    "2. Either direct answer text or <|silence|>:\n"
    "   direct text = answer for the current frame/question\n"
    "   <|silence|> = nothing to report\n\n"
    "The sensing token is a causal command for what to observe after the current\n"
    "frame. The last high-resolution frame of a segment may therefore emit\n"
    "<|sense_lo|> while still producing text for that frame."
)


def system_prompt() -> str:
    explicit = os.environ.get("OVO_STREAMO_SYSTEM_PROMPT")
    if explicit is not None:
        return explicit
    use_legacy = os.environ.get("OVO_STREAMO_USE_SYSTEM_PROMPT", "0").strip() == "1"
    return LEGACY_SYSTEM if use_legacy else ""


def system_messages() -> list[dict]:
    prompt = system_prompt()
    return [{"role": "system", "content": prompt}] if prompt else []


def _install_streamoadaptive2_globals() -> None:
    """Patch the base module because its class methods resolve globals there."""
    base.SYSTEM = system_prompt()
    base.SENSE_HI = SENSE_HI
    base.SENSE_LO = SENSE_LO
    base.DISCOURSE_TOKENS = DISCOURSE_TOKENS
    base.ASSISTANT_PREFIX = ASSISTANT_PREFIX


def build_user_message(frame_path: str, text_prefix: str, ts: float) -> dict:
    before = f"<{ts:.1f} seconds>"
    after = f"\n{text_prefix.strip()}" if text_prefix else ""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": before},
            {"type": "image", "image": frame_path},
            {"type": "text", "text": after},
        ],
    }


def strip_stream_markup(text: str) -> str:
    cleaned = text or ""
    cleaned = cleaned.replace(SENSE_HI, " ").replace(SENSE_LO, " ")
    for tok in DISCOURSE_TOKENS:
        cleaned = cleaned.replace(tok, " ")
    cleaned = cleaned.replace("<|im_end|>", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_stream_turn(text: str) -> dict:
    stripped = (text or "").strip()
    sense = None
    if stripped.startswith(SENSE_HI):
        sense = SENSE_HI
        stripped = stripped[len(SENSE_HI) :].strip()
    elif stripped.startswith(SENSE_LO):
        sense = SENSE_LO
        stripped = stripped[len(SENSE_LO) :].strip()

    tag = None
    if stripped.startswith("<|silence|>"):
        tag = "<|silence|>"
        stripped = stripped[len("<|silence|>") :].strip()
    else:
        # Strip discourse tags before parsing the answer text.
        for tok in LEGACY_DISCOURSE_TOKENS:
            if stripped.startswith(tok):
                stripped = stripped[len(tok) :].strip()
                break

    return {
        "sense": sense,
        "tag": tag,
        "text": stripped.replace("<|im_end|>", "").strip(),
    }


def normalize_stream_turn(text: str) -> str:
    parsed = parse_stream_turn(text)
    if not parsed["sense"]:
        return (text or "").strip()
    if parsed["tag"] == "<|silence|>":
        return f"{parsed['sense']} <|silence|>"
    if not parsed["text"]:
        return f"{parsed['sense']} <|silence|>"
    return f"{parsed['sense']} {parsed['text']}".strip()


def parse_sense(text: str, default: str = "low") -> str:
    if SENSE_HI in (text or ""):
        return "hi"
    if SENSE_LO in (text or ""):
        return "low"
    return default


def _patch_base_functions() -> None:
    base.build_user_message = build_user_message
    base.strip_stream_markup = strip_stream_markup
    base.parse_stream_turn = parse_stream_turn
    base.normalize_stream_turn = normalize_stream_turn
    base.parse_sense = parse_sense


_install_streamoadaptive2_globals()
_patch_base_functions()


class EvalStreamoAdaptive2Qwen25(EvalStreamoQwen35QStart):
    def _model_init(self) -> None:
        _install_streamoadaptive2_globals()
        _patch_base_functions()
        super()._model_init()

    def _max_eval_tokens(self) -> int:
        return int(os.environ.get("OVO_STREAMO_MAX_CONTEXT_TOKENS", os.environ.get("STREAMO_MAX_LENGTH", "22000")))

    def _render_generation_prompt(self, messages: list[dict]) -> str:
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        ) + ASSISTANT_PREFIX

    def _processor_message_system(self) -> dict:
        return {"role": "system", "content": system_prompt()}

    def _single_token_id(self, token: str) -> int | None:
        token = {
            "</Start>": "<|start|>",
            "</Append>": "<|append|>",
            "</Carry>": "<|carry|>",
            "</Silence>": "<|silence|>",
            "<sense_hi>": "<|sense_hi|>",
            "<sense_lo>": "<|sense_lo|>",
        }.get(token, token)
        token_ids = self.processor.tokenizer.encode(token, add_special_tokens=False)
        return int(token_ids[0]) if len(token_ids) == 1 else None

    def _fits_token_budget(self, messages: list[dict]) -> bool:
        max_tokens = self._max_eval_tokens()
        if max_tokens <= 0:
            return True
        prompt = self._render_generation_prompt(messages)
        inputs = self._processor_inputs(prompt, messages)
        return int(inputs["input_ids"].shape[-1]) <= max_tokens

    def _messages_from_window(
        self,
        window: list[dict],
        question_prompt: str,
        repeat_query_at_window_start: bool,
    ) -> list[dict]:
        rebase_window_ts = os.environ.get("OVO_STREAMO_REBASE_WINDOW_TS", "1").strip() == "1"
        ts_base = float(window[0]["ts"]) if rebase_window_ts else 0.0
        messages: list[dict] = system_messages()
        for idx, record in enumerate(window):
            local_ts = round(float(record["ts"]) - ts_base, 1)
            prefix = record.get("text_prefix", "")
            if idx == 0 and repeat_query_at_window_start:
                prefix = question_prompt
            messages.append(build_user_message(record["frame_path"], prefix, local_ts))
            assistant = record.get("assistant")
            if assistant is not None:
                messages.append({"role": "assistant", "content": assistant})
        return messages

    def _build_window_messages(self, records: list[dict], question_prompt: str) -> list[dict]:
        if not records:
            return system_messages()

        query_already_injected = bool(question_prompt) and any(record.get("text_prefix") for record in records)

        def build_recent_window(keep_count: int) -> list[dict]:
            window = records[-keep_count:]
            query_visible = any(record.get("text_prefix") for record in window)
            repeat_query = query_already_injected and not query_visible
            return self._messages_from_window(window, question_prompt, repeat_query)

        best_messages = None
        best_keep = 0
        probe_keep = 1
        max_records_env = os.environ.get("OVO_STREAMO_WINDOW_MAX_RECORDS", "").strip()
        if max_records_env:
            max_records = int(max_records_env)
        else:
            max_records = int(getattr(self.args, "video_max_frames", 64) or 0)
        total_records = len(records)
        if max_records > 0:
            total_records = min(total_records, max_records)

        # Tokenization/image preprocessing is the expensive part of OVO eval. The
        # previous linear scan reprocessed hundreds of frame windows on long clips.
        # Search by recent-window size instead: the largest fitting suffix gives
        # the same budgeted behavior with O(log n) processor calls.
        while probe_keep <= total_records:
            messages = build_recent_window(probe_keep)
            if self._fits_token_budget(messages):
                best_messages = messages
                best_keep = probe_keep
                if probe_keep == total_records:
                    break
                probe_keep = min(total_records, probe_keep * 2)
            else:
                break

        if best_messages is not None and best_keep < total_records:
            low = best_keep + 1
            high = min(total_records, probe_keep - 1)
            while low <= high:
                mid = (low + high) // 2
                messages = build_recent_window(mid)
                if self._fits_token_budget(messages):
                    best_messages = messages
                    best_keep = mid
                    low = mid + 1
                else:
                    high = mid - 1

        if best_messages is not None:
            return best_messages

        # Last-resort path: keep only the current frame. If the original query is
        # out of view, reinsert it at local t=0 as required by the eval contract.
        window = records[-1:]
        query_visible = any(record.get("text_prefix") for record in window)
        repeat_query = query_already_injected and not query_visible
        return self._messages_from_window(window, question_prompt, repeat_query)

    def _decode_turn_from_logits(
        self,
        logits,
        past_key_values,
        forced_sense: str | None,
        forced_tag: str | None = None,
        include_sense: bool = True,
    ):
        if forced_tag == "</Start>":
            forced_tag = "<|start|>"
        return super()._decode_turn_from_logits(
            logits,
            past_key_values,
            forced_sense,
            forced_tag=forced_tag,
            include_sense=include_sense,
        )

    def _generate_turn_cached(self, *args, **kwargs):
        raise RuntimeError("KV-cache OVO mode is disabled for StreamoAdaptive2 token-budget evaluation.")
