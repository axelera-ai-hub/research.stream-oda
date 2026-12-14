"""
Training-faithful Streamo Qwen3.5 adapter for OVO-Bench.

Unlike a one-shot video-QA adapter, this runs the checkpoint in the same
streaming regime used by training:
- training system prompt
- timestamped user turns
- assistant turns fed back into history
- sense-driven next-second sampling (1 fps vs 3 fps)

The official OVO-Bench task split, prompt templates, results format, and
scoring are preserved.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from constant import BR_PROMPT_TEMPLATE, CRR_PROMPT_TEMPLATE, REC_PROMPT_TEMPLATE, SSR_PROMPT_TEMPLATE
from utils.OVOBench import OVOBenchOffline

_RANDOM_SEED = os.environ.get("OVO_STREAMO_RANDOM_SEED", "").strip()
if _RANDOM_SEED:
    random.seed(int(_RANDOM_SEED))

SYSTEM = (
    "You are a streaming video understanding assistant.\n"
    "You receive video frames one at a time, each prefixed with an explicit textual\n"
    "timestamp such as <3.0 seconds>.\n\n"
    "At each step you MUST emit:\n"
    "1. The active sensing token at every observed frame:\n"
    "   <|sense_hi|> = continue high observation rate for the next local interval\n"
    "   <|sense_lo|> = return to low observation rate after this frame\n\n"
    "2. A discourse token:\n"
    "   <|start|> = begin a new description (followed by text)\n"
    "   <|append|> = add a detail to the current description (followed by text)\n"
    "   <|carry|> = continue emitting text from a previous Start/Append\n"
    "   <|silence|> = nothing to report\n\n"
    "The sensing token is a causal command for what to observe after the current\n"
    "frame. The last high-resolution frame of a segment may therefore emit\n"
    "<|sense_lo|> while still producing text for that frame.\n"
    "Whenever text is present, emit the sensing token first and the discourse token second."
)

FRAME_CACHE_DIR = Path(
    os.getenv(
        "OVO_STREAMO_FRAME_CACHE_DIR",
        "ovo_stream_frames",
    )
)
TRAIN_MIN_PIXELS = int(os.getenv("MIN_PIXELS", "3136"))
TRAIN_MAX_PIXELS = int(os.getenv("MAX_PIXELS", "100352"))
SENSE_HI = "<|sense_hi|>"
SENSE_LO = "<|sense_lo|>"
DISCOURSE_TOKENS = ("<|start|>", "<|append|>", "<|carry|>", "<|silence|>")
MULTICHOICE_TASKS = {"EPM", "ASI", "HLD", "STU", "OJR", "ATR", "ACR", "OCR", "FPD"}
YESNO_TASKS = {"CRR", "SSR"}
RESPONSE_STATE_TASKS = {"CRR"}
ASSISTANT_PREFIX = "<|im_start|>assistant\n"


def _use_system_prompt() -> bool:
    return os.environ.get("OVO_STREAMO_USE_SYSTEM_PROMPT", "0").strip() == "1"


def _build_br_prompt(question: str, options: list[str]) -> str:
    style = os.environ.get("OVO_STREAMO_MC_PROMPT_STYLE", "").strip().lower()
    if style == "streamo":
        opts = "\n".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(options))
        return (
            f"{question}\n"
            f"{opts}\n"
            "Please provide your answer by stating the letter followed by the full option."
        )
    formatted_options = "; ".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(options)) + ";"
    return BR_PROMPT_TEMPLATE.format(question, formatted_options)


def _build_rec_prompt(activity: str) -> str:
    options = "\n".join(f"{chr(65 + i)}. {i + 1}" for i in range(10))
    return REC_PROMPT_TEMPLATE.format(activity.strip(), options)


def _build_ssr_prompt(step: str) -> str:
    style = os.environ.get("OVO_STREAMO_SSR_PROMPT_STYLE", "").strip().lower()
    if style in {"streamo", "streamo_repo", "official_repo"}:
        return (
            "Watch the following video and temporally localize the event. "
            "Respond once it has finished and summarize its time period. "
            "The given event is:\n"
            f"'{step}'"
        )
    return SSR_PROMPT_TEMPLATE.format(step)


def _build_crr_prompt(question: str) -> str:
    style = os.environ.get("OVO_STREAMO_CRR_PROMPT_STYLE", "").strip().lower()
    if style in {"latestframes_yesno", "latest_frames_yesno"}:
        return (
            "The following question are relevant to the latest frames, i.e. the end of the video.\n"
            f"{question}\n"
            "Decide whether existing visual content, provide enough information for answering the question.\n"
            "Answer only with \"Yes\" or \"No\".\n"
            "Do not include any additional text or explanation in your response."
        )
    if style in {"direct_ab_yesno", "direct_a_yes_b_no"}:
        return (
            f"{question}\n"
            "Decide whether existing visual content, provide enough information for answering the question.\n"
            "Answer only with A. \"Yes\" or B. \"No\"."
        )
    if style in {"training", "training_ayes_bno", "ayes_bno", "a_yes_b_no"}:
        return (
            "Does the visual content now provide enough information to answer this question: "
            f"{question}\n"
            "Options:\n"
            "A. Yes\n"
            "B. No\n"
            "Please provide your answer by stating the letter followed by the full option."
        )
    if style in {"bare", "question_only"}:
        return question or ""
    return CRR_PROMPT_TEMPLATE.format(question)


def _crr_invert_letters() -> bool:
    explicit = os.environ.get("OVO_STREAMO_CRR_INVERT_LETTERS", "").strip()
    if explicit:
        return explicit == "1"
    style = os.environ.get("OVO_STREAMO_CRR_PROMPT_STYLE", "").strip().lower()
    if style in {"training", "training_ayes_bno", "ayes_bno", "a_yes_b_no", "bare", "question_only", "latestframes_yesno", "latest_frames_yesno", "direct_ab_yesno", "direct_a_yes_b_no"}:
        return False
    return True


def get_video_meta(video_file_name: str) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(video_file_name)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_file_name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames <= 0:
        raise ValueError(f"Empty video: {video_file_name}")
    last_second = int((total_frames - 1) / fps)
    return fps, total_frames, last_second


def rec_chunk_file_boundaries(max_chunk_path: str) -> list[dict]:
    """Return OVO REC prefix chunks; these are not independent reset segments."""
    path = Path(max_chunk_path)
    match = re.match(r"^(?P<sample_id>.+)_(?P<chunk_i>\d+)$", path.stem)
    if not match:
        return []
    sample_id = match.group("sample_id")
    selected_chunk_i = int(match.group("chunk_i"))
    rows = []
    for chunk_path in sorted(path.parent.glob(f"{sample_id}_*.mp4")):
        chunk_match = re.match(rf"^{re.escape(sample_id)}_(\d+)$", chunk_path.stem)
        if not chunk_match:
            continue
        chunk_i = int(chunk_match.group(1))
        try:
            fps, total_frames, last_second = get_video_meta(str(chunk_path))
            duration_seconds = total_frames / fps
        except Exception:
            fps = total_frames = last_second = duration_seconds = None
        rows.append(
            {
                "chunk_index": chunk_i,
                "path": str(chunk_path),
                "is_selected_for_trajectory": chunk_i == selected_chunk_i,
                "local_start_second": 0.0,
                "local_end_second": duration_seconds,
                "last_cached_second": last_second,
                "note": "OVO REC chunk files are cumulative prefixes, not independent count-reset segments.",
            }
        )
    return rows


def rec_occurrence_boundaries(rec_annotation: dict | None) -> list[dict]:
    if not rec_annotation:
        return []
    start_times = rec_annotation.get("start_times", [])
    end_times = rec_annotation.get("end_times", [])
    rows = []
    for i, start in enumerate(start_times):
        end = end_times[i] if i < len(end_times) else None
        rows.append(
            {
                "occurrence_index": i,
                "start_second": start,
                "end_second": end,
                "count_after_end": i + 1,
            }
        )
    return rows


def extract_frame(video_path: str, t_seconds: float) -> str:
    FRAME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{video_path}|{t_seconds:.3f}".encode("utf-8")).hexdigest()
    out = FRAME_CACHE_DIR / f"{key}.jpg"
    if out.exists():
        return str(out)
    fps, total_frames, _ = get_video_meta(video_path)
    frame_idx = max(0, min(total_frames - 1, int(round(t_seconds * fps))))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Failed to read frame at {t_seconds:.3f}s from {video_path}")
    cv2.imwrite(str(out), frame)
    return str(out)


def build_user_message(frame_path: str, text_prefix: str, ts: float) -> dict:
    stream_suffix = "<stream>\n" if os.environ.get("OVO_STREAMO_ADAPT_TO_TRAINING", "0").strip() == "1" else ""
    content = [
        {"type": "text", "text": f"<{ts:.1f} seconds>\n{stream_suffix}"},
        {"type": "image", "image": frame_path},
    ]
    if text_prefix:
        content.append({"type": "text", "text": "\n" + text_prefix})
    return {"role": "user", "content": content}


def _window_records(records: list[dict], max_rounds: int) -> list[dict]:
    if max_rounds <= 0:
        return records
    return records[-max_rounds:]


def sample_times_for_second(second: int, mode: str, last_second: int) -> list[float]:
    if second >= last_second:
        return [float(second)]
    if mode == "hi":
        return [round(second + offset, 1) for offset in (0.0, 0.3, 0.7)]
    return [float(second)]


def is_second_boundary(ts: float) -> bool:
    return abs(float(ts) - round(float(ts))) < 1e-4


def strip_stream_markup(text: str) -> str:
    cleaned = text
    cleaned = cleaned.replace(SENSE_HI, " ").replace(SENSE_LO, " ")
    for tok in DISCOURSE_TOKENS:
        cleaned = cleaned.replace(tok, " ")
    cleaned = cleaned.replace("<|im_end|>", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_answer_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(a|an|the|with|in|on|at|of|to|for)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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
    for tok in DISCOURSE_TOKENS:
        if stripped.startswith(tok):
            tag = tok
            stripped = stripped[len(tok) :].strip()
            break

    return {
        "sense": sense,
        "tag": tag,
        "text": stripped.replace("<|im_end|>", "").strip(),
    }


def normalize_stream_turn(text: str) -> str:
    parsed = parse_stream_turn(text)
    if not parsed["sense"] or not parsed["tag"]:
        return (text or "").strip()
    if parsed["tag"] != DISCOURSE_TOKENS[-1] and not parsed["text"]:
        return f"{parsed['sense']} {DISCOURSE_TOKENS[-1]}"
    parts = [parsed["sense"], parsed["tag"]]
    if parsed["text"] and parsed["tag"] != DISCOURSE_TOKENS[-1]:
        parts.append(parsed["text"])
    return " ".join(parts).strip()


def parse_sense(text: str, default: str = "low") -> str:
    if SENSE_HI in text:
        return "hi"
    if SENSE_LO in text:
        return "low"
    return default


def force_sense_prefix(text: str, forced_mode: str | None) -> str:
    if forced_mode not in {"hi", "low"}:
        return text
    forced_token = SENSE_HI if forced_mode == "hi" else SENSE_LO
    stripped = text.lstrip()
    leading_ws = text[: len(text) - len(stripped)]
    if stripped.startswith(SENSE_HI):
        return leading_ws + forced_token + stripped[len(SENSE_HI) :]
    if stripped.startswith(SENSE_LO):
        return leading_ws + forced_token + stripped[len(SENSE_LO) :]
    return f"{forced_token} {stripped}"


def extract_choice_answer(text: str, options: list[str] | None = None) -> str | None:
    cleaned = strip_stream_markup(text)
    match = re.search(r"^\s*([A-D])\s*[\.\):]\s*", cleaned, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.fullmatch(r"\s*([A-D])\s*", cleaned, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    if options:
        normalized = _normalize_answer_text(cleaned)
        if not normalized:
            return None
        for idx, opt in enumerate(options):
            opt_norm = _normalize_answer_text(opt)
            if opt_norm and (opt_norm in normalized or normalized in opt_norm):
                return chr(65 + idx)
    return None


def extract_yes_no(text: str, invert_letters: bool = False) -> str | None:
    cleaned = strip_stream_markup(text)
    cleaned = (
        cleaned.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .strip()
    )
    cleaned = re.sub(
        r"^\s*(?:answer|response|final answer|the answer)\s*(?:is|:)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    full_option = re.search(
        r"^\s*([AB])\s*(?:[\.\):])?\s*[\"']?\s*(yes|no)\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if full_option:
        return "Y" if full_option.group(2).lower() == "yes" else "N"
    letter = re.search(r"^\s*([AB])\s*(?:[\.\):]|$)", cleaned, flags=re.IGNORECASE)
    if letter:
        if invert_letters:
            return "N" if letter.group(1).upper() == "A" else "Y"
        return "Y" if letter.group(1).upper() == "A" else "N"
    match = re.search(r"\b(yes|no|y|n)\b", cleaned, flags=re.IGNORECASE)
    if not match:
        return None
    token = match.group(1).lower()
    return "Y" if token in {"yes", "y"} else "N"


def extract_count(text: str) -> str | None:
    cleaned = strip_stream_markup(text)
    letter = re.search(r"\b([A-J])(?:[\.\):]|\b)", cleaned, flags=re.IGNORECASE)
    if letter:
        return str(ord(letter.group(1).upper()) - ord("A") + 1)
    match = re.search(r"\b\d+\b", cleaned)
    return match.group(0) if match else None


class EvalStreamoQwen35(OVOBenchOffline):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.args = args
        self._model_init()

    def _model_init(self) -> None:
        model_path = self.args.model_path
        load_kwargs = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                attn_implementation="flash_attention_3",
                **load_kwargs,
            )
        except Exception:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                **load_kwargs,
            )
        if hasattr(self.model.config, "text_config"):
            self.model.config.text_config.use_cache = True
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.use_cache = True
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=TRAIN_MIN_PIXELS,
            max_pixels=TRAIN_MAX_PIXELS,
        )

    def _write_debug_trace(self, trace_name: str | None, payload: dict) -> None:
        debug_dir = getattr(self.args, "debug_dir", None)
        if not debug_dir or not trace_name:
            return
        out_dir = Path(debug_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{trace_name}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    def _append_debug_step(self, trace_name: str | None, payload: dict) -> None:
        debug_dir = getattr(self.args, "debug_dir", None)
        if not debug_dir or not trace_name:
            return
        out_dir = Path(debug_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{trace_name}.jsonl"
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def build_prompt(self, task, question, options, _anno_, index):
        if task in MULTICHOICE_TASKS:
            return _build_br_prompt(question, options)
        if task == "REC":
            return _build_rec_prompt(_anno_["activity"])
        if task == "SSR":
            step = _anno_["test_info"][index]["step"]
            return _build_ssr_prompt(step)
        if task == "CRR":
            return _build_crr_prompt(_anno_["question"])
        return question or ""

    @staticmethod
    def _oracle_event_control_enabled() -> bool:
        return os.environ.get("OVO_STREAMO_ORACLE_EVENT_CONTROL", "0").strip() == "1"

    @staticmethod
    def _oracle_force_low_outside() -> bool:
        return os.environ.get("OVO_STREAMO_ORACLE_FORCE_LOW_OUTSIDE", "1").strip() == "1"

    @staticmethod
    def _oracle_sense_at(
        ts: float,
        intervals: list[tuple[float, float]] | None,
        fallback: str | None = None,
    ) -> str | None:
        if not intervals:
            return fallback
        t = float(ts)
        for start, end in intervals:
            if float(start) <= t <= float(end):
                return "hi"
        return "low" if EvalStreamoQwen35._oracle_force_low_outside() else fallback

    @staticmethod
    def _normalise_oracle_start_seconds(values) -> list[float]:
        if values is None:
            return []
        if isinstance(values, (int, float)):
            return [float(values)]
        return [float(value) for value in values]

    def _build_window_messages(self, records: list[dict], question_prompt: str) -> list[dict]:
        max_rounds = int(getattr(self.args, "max_rounds", 48))
        visual_records = [record for record in records if record.get("frame_path")]
        window = _window_records(visual_records, max_rounds)
        if not window:
            return [{"role": "system", "content": SYSTEM}] if _use_system_prompt() else []

        query_already_injected = bool(question_prompt) and any(record.get("text_prefix") for record in records)
        query_visible_in_window = any(record.get("text_prefix") for record in window)
        repeat_query_at_window_start = query_already_injected and not query_visible_in_window

        rebase_window_ts = os.environ.get("OVO_STREAMO_REBASE_WINDOW_TS", "0").strip() == "1"
        # When evaluation starts from the query, match training-style local
        # timestamps. If the window later slides past the original query, the
        # re-injected query also becomes the local start of the visible chunk.
        ts_base = float(window[0]["ts"]) if rebase_window_ts else 0.0
        messages: list[dict] = []
        if _use_system_prompt():
            messages.append({"role": "system", "content": SYSTEM})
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

    @staticmethod
    def _collect_visual_inputs(messages: list[dict]) -> tuple[list, list]:
        images = []
        videos = []
        for msg in messages:
            if msg.get("image"):
                images.append(Image.open(msg["image"]).convert("RGB"))
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image":
                        image = item["image"]
                        if isinstance(image, (str, os.PathLike)):
                            image = Image.open(image).convert("RGB")
                        images.append(image)
                    elif item.get("type") == "video":
                        video = item["video"]
                        if isinstance(video, list):
                            frames = [
                                Image.open(frame).convert("RGB") if isinstance(frame, (str, os.PathLike)) else frame
                                for frame in video
                            ]
                            videos.append(frames)
                        elif isinstance(video, (str, os.PathLike)):
                            videos.append([Image.open(video).convert("RGB")])
                        else:
                            videos.append(video)
        return images, videos

    @staticmethod
    def _collect_images(messages: list[dict]) -> list[str]:
        images, _ = EvalStreamoQwen35._collect_visual_inputs(messages)
        return images

    def _processor_inputs(self, prompt: str, messages: list[dict]):
        images, videos = self._collect_visual_inputs(messages)
        kwargs = {
            "text": [prompt],
            "return_tensors": "pt",
            "padding": True,
        }
        if videos:
            kwargs["videos"] = videos
        if images:
            kwargs["images"] = images
        return self.processor(**kwargs)

    def _render_generation_prompt(self, messages: list[dict]) -> str:
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        ) + ASSISTANT_PREFIX

    def _decode_turn_from_logits(
        self,
        logits,
        past_key_values,
        forced_sense: str | None,
        forced_tag: str | None = None,
        include_sense: bool = True,
    ):
        """Decode a direct-answer turn with optional sensing and silence."""
        generated_ids: list[int] = []
        max_new_tokens = int(getattr(self.args, "max_new_tokens", 128))
        temperature = max(0.0, float(getattr(self.args, "temperature", 0.0)))
        eos_id = self.processor.tokenizer.eos_token_id
        sense_token_ids, _ = self._control_token_ids()
        self._last_decode_debug = {"temperature": temperature, "ignored_forced_tag": forced_tag}
        silence_token_id = self._single_token_id(DISCOURSE_TOKENS[-1])
        space_token_ids = self.processor.tokenizer.encode(" ", add_special_tokens=False)
        space_token_id = int(space_token_ids[0]) if len(space_token_ids) == 1 else None

        forced_token_id = None
        if forced_sense in {"hi", "low"}:
            forced_token = SENSE_HI if forced_sense == "hi" else SENSE_LO
            forced_token_id = self._single_token_id(forced_token)

        stop_ids = {token_id for token_id in (eos_id, silence_token_id) if token_id is not None}
        for token in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
            token_id = self._single_token_id(token)
            if token_id is not None:
                stop_ids.add(token_id)
        suppress_control_at_forced_answer = (
            os.environ.get("OVO_STREAMO_SUPPRESS_CONTROL_AT_FORCED_ANSWER", "0").strip() == "1"
            and forced_tag is not None
        )
        forced_answer_block_ids = {
            token_id
            for token_id in ([silence_token_id] + list(sense_token_ids) + list(self._control_token_ids()[1]))
            if token_id is not None
        }

        for step_idx in range(max_new_tokens):
            if include_sense and step_idx == 0:
                allowed_ids = [forced_token_id] if forced_token_id is not None else sense_token_ids
                if len(sense_token_ids) == 2:
                    sense_logits = logits[:, sense_token_ids].float()
                    sense_probs = torch.softmax(sense_logits, dim=-1)[0]
                    self._last_decode_debug["sense_candidates"] = {
                        self.processor.tokenizer.decode([token_id], skip_special_tokens=False): {
                            "logit": float(logits[0, token_id].float().item()),
                            "prob_two_way": float(prob.item()),
                        }
                        for token_id, prob in zip(sense_token_ids, sense_probs)
                    }
                next_id = self._sample_allowed(logits, allowed_ids, temperature)
            elif include_sense and step_idx == 1:
                next_id = int(space_token_id) if space_token_id is not None else int(torch.argmax(logits, dim=-1).item())
            else:
                if step_idx == (2 if include_sense else 0):
                    top_values, top_indices = torch.topk(logits.float()[0], k=min(20, logits.shape[-1]))
                    self._last_decode_debug["first_free_token_top20"] = [
                        {
                            "token_id": int(token_id.item()),
                            "token": self.processor.tokenizer.decode([int(token_id.item())], skip_special_tokens=False),
                            "logit": float(value.item()),
                        }
                        for value, token_id in zip(top_values, top_indices)
                    ]
                sample_logits = logits
                if suppress_control_at_forced_answer and forced_answer_block_ids:
                    sample_logits = logits.clone()
                    sample_logits[:, list(forced_answer_block_ids)] = -torch.inf
                    if step_idx == (2 if include_sense else 0):
                        top_values, top_indices = torch.topk(sample_logits.float()[0], k=min(20, sample_logits.shape[-1]))
                        self._last_decode_debug["first_free_token_top20_after_control_suppression"] = [
                            {
                                "token_id": int(token_id.item()),
                                "token": self.processor.tokenizer.decode([int(token_id.item())], skip_special_tokens=False),
                                "logit": float(value.item()),
                            }
                            for value, token_id in zip(top_values, top_indices)
                        ]
                        self._last_decode_debug["suppressed_control_at_forced_answer"] = True
                next_id = self._sample_allowed(sample_logits, [], temperature)

            generated_ids.append(next_id)
            outputs = self._cached_forward_token(next_id, past_key_values)
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            if next_id in stop_ids:
                break

        text_ids = [token_id for token_id in generated_ids if token_id != eos_id]
        gen_text = self.processor.tokenizer.decode(text_ids, skip_special_tokens=False)
        for marker in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
            gen_text = gen_text.split(marker)[0]
        return normalize_stream_turn(gen_text.strip()), past_key_values

    def _generate_turn(
        self,
        messages: list[dict],
        forced_sense: str | None = None,
        forced_tag: str | None = None,
        include_sense: bool = True,
    ) -> str:
        sense_token_ids, discourse_token_ids = self._control_token_ids()
        controls_available = (not include_sense or len(sense_token_ids) == 2)
        freeform_forced_start = (not controls_available) and forced_tag == DISCOURSE_TOKENS[0]
        if freeform_forced_start:
            messages = self._answer_only_messages(messages)
        prompt = self._render_generation_prompt(messages)
        inputs = self._processor_inputs(prompt, messages)
        target_device = next(self.model.parameters()).device
        inputs = inputs.to(target_device)
        if not controls_available:
            max_new_tokens = int(getattr(self.args, "max_new_tokens", 128))
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            prompt_len = int(inputs["input_ids"].shape[-1])
            gen_ids = output_ids[0, prompt_len:]
            gen_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
            gen_text = gen_text.split("<|im_end|>")[0].strip()
            self._last_decode_debug = {
                "freeform_decode": True,
                "reason": "stream control tokens are not single tokenizer tokens",
                "answer_only_forced_start": freeform_forced_start,
            }
            if freeform_forced_start:
                return strip_stream_markup(gen_text)
            return normalize_stream_turn(gen_text)
        with torch.inference_mode():
            outputs = self.model(
                **inputs,
                use_cache=True,
                logits_to_keep=1,
            )
        generated, _ = self._decode_turn_from_logits(
            outputs.logits[:, -1, :],
            outputs.past_key_values,
            forced_sense,
            forced_tag,
            include_sense=include_sense,
        )
        return generated

    @staticmethod
    def _answer_only_messages(messages: list[dict]) -> list[dict]:
        instruction = (
            "Oracle control says this is the answer moment. Ignore any previous stream-control "
            "format requirement. Do not output <|sense_hi|>, <|sense_lo|>, <|start|>, "
            "<|append|>, <|carry|>, or <|silence|>. Output only the final answer for the "
            "current question. For yes/no questions, answer only Yes or No. For counting "
            "questions, answer only the count as a number or option letter. For multiple-choice "
            "questions, answer with the option letter followed by the option text."
        )
        answer_messages: list[dict] = []
        for msg in messages:
            if msg.get("role") == "system":
                continue
            new_msg = dict(msg)
            content = msg.get("content")
            if isinstance(content, list):
                new_msg["content"] = [dict(item) for item in content]
            answer_messages.append(new_msg)
        for msg in reversed(answer_messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                content.append({"type": "text", "text": "\n\n" + instruction})
            else:
                msg["content"] = f"{content or ''}\n\n{instruction}".strip()
            return answer_messages
        answer_messages.append({"role": "user", "content": instruction})
        return answer_messages

    def _processor_message_system(self) -> dict:
        return {"role": "system", "content": SYSTEM}

    def _cached_fragment_inputs(self, frame_path: str, text_prefix: str, ts: float, include_system: bool):
        messages = []
        if include_system and _use_system_prompt():
            messages.append(self._processor_message_system())
        messages.append(build_user_message(frame_path, text_prefix, ts))
        prompt = self._render_generation_prompt(messages)
        inputs = self._processor_inputs(prompt, messages)
        target_device = next(self.model.parameters()).device
        return inputs.to(target_device)

    def _cached_position_ids(self, inputs, past_key_values):
        if past_key_values is None or "pixel_values" not in inputs:
            return None
        if "mm_token_type_ids" not in inputs or "image_grid_thw" not in inputs:
            return None

        inner = self.model.model
        input_ids = inputs["input_ids"]
        mm_token_type_ids = inputs["mm_token_type_ids"]
        image_grid_thw = inputs.get("image_grid_thw")
        video_grid_thw = inputs.get("video_grid_thw")
        local_pos_ids, _ = inner.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=None,
        )

        batch_size = input_ids.shape[0]
        past_len = int(past_key_values.get_seq_length())
        old_delta = inner.rope_deltas
        if old_delta is None:
            old_delta = torch.zeros(batch_size, 1, dtype=torch.long, device=input_ids.device)
        old_delta = old_delta.to(device=input_ids.device, dtype=torch.long)
        if old_delta.shape[0] != batch_size:
            old_delta = old_delta.repeat_interleave(batch_size // old_delta.shape[0], dim=0)

        offset = old_delta + past_len
        position_ids = local_pos_ids.to(input_ids.device) + offset.view(1, batch_size, 1)
        max_pos = position_ids.amax(dim=(0, 2))
        inner.rope_deltas = (max_pos + 1 - (past_len + input_ids.shape[1])).view(batch_size, 1)
        return position_ids

    def _cached_forward_fragment(self, inputs, past_key_values):
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "past_key_values": past_key_values,
            "use_cache": True,
            "logits_to_keep": 1,
        }
        for key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_token_type_ids"):
            if key in inputs:
                model_inputs[key] = inputs[key]
        position_ids = self._cached_position_ids(inputs, past_key_values)
        if position_ids is not None:
            model_inputs["position_ids"] = position_ids
        with torch.inference_mode():
            return self.model(**model_inputs)

    def _cached_forward_token(self, token_id: int, past_key_values):
        target_device = next(self.model.parameters()).device
        input_ids = torch.tensor([[token_id]], dtype=torch.long, device=target_device)
        with torch.inference_mode():
            return self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )

    def _single_token_id(self, token: str) -> int | None:
        token_ids = self.processor.tokenizer.encode(token, add_special_tokens=False)
        return int(token_ids[0]) if len(token_ids) == 1 else None

    def _control_token_ids(self) -> tuple[list[int], list[int]]:
        sense_ids = [
            token_id
            for token_id in (self._single_token_id(SENSE_HI), self._single_token_id(SENSE_LO))
            if token_id is not None
        ]
        discourse_ids = [
            token_id
            for token_id in (self._single_token_id(token) for token in DISCOURSE_TOKENS)
            if token_id is not None
        ]
        return sense_ids, discourse_ids

    @staticmethod
    def _argmax_allowed(logits: torch.Tensor, allowed_ids: list[int]) -> int:
        if not allowed_ids:
            return int(torch.argmax(logits, dim=-1).item())
        masked_logits = torch.full_like(logits, -torch.inf)
        masked_logits[:, allowed_ids] = logits[:, allowed_ids]
        return int(torch.argmax(masked_logits, dim=-1).item())

    @staticmethod
    def _sample_allowed(logits: torch.Tensor, allowed_ids: list[int], temperature: float) -> int:
        if temperature <= 0:
            return EvalStreamoQwen35._argmax_allowed(logits, allowed_ids)
        if allowed_ids:
            selected_logits = logits[:, allowed_ids].float() / temperature
            probs = torch.softmax(selected_logits, dim=-1)
            sampled = torch.multinomial(probs[0], num_samples=1).item()
            return int(allowed_ids[sampled])
        probs = torch.softmax(logits.float()[0] / temperature, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _generate_turn_cached(
        self,
        frame_path: str,
        text_prefix: str,
        ts: float,
        past_key_values,
        include_system: bool,
        forced_sense: str | None,
        forced_tag: str | None = None,
        include_sense: bool = True,
    ):
        inputs = self._cached_fragment_inputs(frame_path, text_prefix, ts, include_system=include_system)
        outputs = self._cached_forward_fragment(inputs, past_key_values)
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        return self._decode_turn_from_logits(logits, past_key_values, forced_sense, forced_tag, include_sense=include_sense)

    def inference(
        self,
        video_file_name,
        prompt,
        question_second=0,
        task="",
        options=None,
        stop_second=None,
        start_second=None,
        trace_name=None,
        answer_wait_start_second=None,
        oracle_sense_intervals: list[tuple[float, float]] | None = None,
        oracle_force_start_seconds=None,
        expected_text_label=None,
    ):
        _, _, last_second = get_video_meta(video_file_name)
        forced_sense = os.environ.get("OVO_STREAMO_FORCE_SENSE", "").strip().lower() or None
        if forced_sense not in {None, "hi", "low"}:
            raise ValueError("OVO_STREAMO_FORCE_SENSE must be unset, 'hi', or 'low'")
        if not self._oracle_event_control_enabled():
            oracle_sense_intervals = None
            oracle_force_start_seconds = None
        disable_fallback = os.environ.get("OVO_STREAMO_DISABLE_FALLBACK", "0").strip() == "1"
        no_early_stop = os.environ.get("OVO_STREAMO_NO_EARLY_STOP", "0").strip() == "1"
        trace_every_step = os.environ.get("OVO_STREAMO_TRACE_EVERY_STEP", "0").strip() == "1"
        trace_jsonl = os.environ.get("OVO_STREAMO_TRACE_JSONL", "0").strip() == "1"
        log_every_step = os.environ.get("OVO_STREAMO_LOG_EVERY_STEP", "0").strip() == "1"
        use_kv_cache = os.environ.get("OVO_STREAMO_KV_CACHE", "0").strip() == "1"
        force_start_at_target = os.environ.get("OVO_STREAMO_FORCE_START_AT_TARGET", "0").strip() == "1"
        max_answer_wait_env = os.environ.get("OVO_STREAMO_MAX_ANSWER_WAIT_SECONDS", "").strip()
        min_post_question_seconds = max(
            0.0,
            float(os.environ.get("OVO_STREAMO_MIN_POST_QUESTION_SECONDS", "5")),
        )
        if question_second < 0:
            question_second = float(last_second)
        if start_second is None and bool(int(getattr(self.args, "streamo_start_at_query", 1))):
            start_second = float(question_second)
        if start_second is None:
            start_second = 0.0
        start_second = max(0.0, min(float(start_second), float(last_second)))
        if stop_second is None:
            stop_second = float(last_second)
        stop_second = min(float(stop_second), float(last_second))
        if start_second > stop_second:
            start_second = stop_second
        question_second = max(start_second, min(float(question_second), stop_second))
        if min_post_question_seconds > 0:
            stop_second = min(float(last_second), max(stop_second, question_second + min_post_question_seconds))
        if max_answer_wait_env:
            max_answer_wait = max(0.0, float(max_answer_wait_env))
            wait_anchor = float(question_second) if answer_wait_start_second is None else float(answer_wait_start_second)
            stop_second = min(stop_second, max(wait_anchor + max_answer_wait, question_second + min_post_question_seconds))
        # Only the deadline policy can request a forced answer.
        force_start_seconds: list[float] = []
        force_start_at_target = False

        question_injected = False
        current_mode = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense) or "low"
        records: list[dict] = []
        final_choice = None
        final_yesno = None
        final_count = None
        response_state_seen = False
        initial_sense = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense)
        last_generated = f"{SENSE_HI if initial_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
        trace = []
        kv_past_key_values = None
        kv_include_system = True
        forced_start_done: set[int] = set()

        for second in range(int(start_second), last_second + 1):
            if second > stop_second:
                break
            second_mode = self._oracle_sense_at(float(second), oracle_sense_intervals, current_mode) or current_mode
            second_times = sample_times_for_second(second, second_mode, last_second)
            last_turn_in_second = last_generated
            next_mode = second_mode
            for ts in second_times:
                if ts < start_second or ts > stop_second:
                    continue
                turn_forced_sense = self._oracle_sense_at(ts, oracle_sense_intervals, forced_sense)
                prefix = ""
                if (not question_injected) and ts >= float(question_second):
                    question_injected = True
                    prefix = prompt

                forced_tag = None
                include_sense = True
                model_prequery = os.environ.get("OVO_STREAMO_MODEL_PREQUERY", "0").strip() == "1"
                if question_injected or model_prequery:
                    if force_start_at_target:
                        pass
                oracle_nonstart = self._oracle_event_control_enabled() and forced_tag is None
                frame_path = extract_frame(video_file_name, ts)
                records.append(
                    {
                        "ts": ts,
                        "frame_path": frame_path,
                        "assistant": None,
                        "text_prefix": prefix,
                    }
                )

                if not question_injected and not model_prequery:
                    silence_token = DISCOURSE_TOKENS[-1]
                    if include_sense:
                        generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {silence_token}"
                    else:
                        generated = silence_token
                else:
                    if oracle_nonstart:
                        generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
                    elif use_kv_cache:
                        text_prefix = prompt if kv_include_system else ""
                        generated, kv_past_key_values = self._generate_turn_cached(
                            frame_path,
                            text_prefix,
                            ts,
                            kv_past_key_values,
                            include_system=kv_include_system,
                            forced_sense=turn_forced_sense,
                            forced_tag=forced_tag,
                            include_sense=include_sense,
                        )
                        kv_include_system = False
                    else:
                        messages = self._build_window_messages(records, prompt)
                        generated = self._generate_turn(
                            messages,
                            forced_sense=turn_forced_sense,
                            forced_tag=forced_tag,
                            include_sense=include_sense,
                        )

                records[-1]["assistant"] = generated
                last_generated = generated
                last_turn_in_second = generated
                parsed_turn = parse_stream_turn(generated)
                if parsed_turn["sense"]:
                    next_mode = parse_sense(generated, default=next_mode)
                parsed_choice = extract_choice_answer(generated, options) if task in MULTICHOICE_TASKS else None
                parsed_yesno = extract_yes_no(generated) if task in YESNO_TASKS else None
                parsed_count = extract_count(generated) if task == "REC" else None
                trace.append(
                    {
                        "ts": ts,
                        "frame_path": frame_path,
                        "question_injected": question_injected,
                        "generated": generated,
                        "sense": parsed_turn["sense"],
                        "tag": parsed_turn["tag"],
                        "text": parsed_turn["text"],
                        "parsed_choice": parsed_choice,
                        "parsed_yesno": parsed_yesno,
                        "parsed_count": parsed_count,
                        "forced_tag": forced_tag,
                        "expected_sensing_token": SENSE_HI if turn_forced_sense == "hi" else SENSE_LO if turn_forced_sense == "low" else None,
                        "expected_tag_token": forced_tag if forced_tag is not None else DISCOURSE_TOKENS[-1],
                        "expected_text_label": expected_text_label,
                        "oracle_forced_sense": turn_forced_sense,
                        "oracle_sense_intervals": oracle_sense_intervals or [],
                        "oracle_force_start_seconds": force_start_seconds,
                        "decode_debug": getattr(self, "_last_decode_debug", {}),
                    }
                )
                if log_every_step:
                    latest_parsed = parsed_choice if task in MULTICHOICE_TASKS else parsed_yesno if task in YESNO_TASKS else parsed_count
                    short_generated = generated.replace("\n", "\\n")
                    if len(short_generated) > 220:
                        short_generated = short_generated[:217] + "..."
                    print(
                        "[stream-step] "
                        f"trace={trace_name} idx={len(trace) - 1} ts={ts:.1f} "
                        f"q={int(question_injected)} sense={parsed_turn['sense']} "
                        f"tag={parsed_turn['tag']} parsed={latest_parsed} "
                        f"generated={short_generated}",
                        flush=True,
                    )
                if trace_jsonl:
                    latest_parsed = None
                    if task in MULTICHOICE_TASKS:
                        latest_parsed = trace[-1]["parsed_choice"]
                    elif task in YESNO_TASKS:
                        latest_parsed = trace[-1]["parsed_yesno"]
                    elif task == "REC":
                        latest_parsed = trace[-1]["parsed_count"]
                    self._append_debug_step(
                        trace_name,
                        {
                            "task": task,
                            "video": video_file_name,
                            "prompt": prompt,
                            "start_second": start_second,
                            "question_second": question_second,
                            "stop_second": stop_second,
                            "step_index": len(trace) - 1,
                            "latest_raw": generated,
                            "latest_parsed": latest_parsed,
                            **trace[-1],
                        },
                    )
                elif trace_every_step:
                    latest_parsed = None
                    if task in MULTICHOICE_TASKS:
                        latest_parsed = trace[-1]["parsed_choice"]
                    elif task in YESNO_TASKS:
                        latest_parsed = trace[-1]["parsed_yesno"]
                    elif task == "REC":
                        latest_parsed = trace[-1]["parsed_count"]
                    self._write_debug_trace(
                        trace_name,
                        {
                            "task": task,
                            "video": video_file_name,
                            "prompt": prompt,
                            "start_second": start_second,
                            "question_second": question_second,
                            "stop_second": stop_second,
                            "trace": trace,
                            "latest_raw": generated,
                            "latest_parsed": latest_parsed,
                            "incomplete": True,
                        },
                    )

                if question_injected:
                    answer_allowed = answer_wait_start_second is None or ts >= float(answer_wait_start_second)
                    if task in RESPONSE_STATE_TASKS and answer_allowed:
                        has_response_text = parsed_turn["tag"] != DISCOURSE_TOKENS[-1] and bool(parsed_turn["text"])
                        if has_response_text:
                            response_state_seen = True
                            if not no_early_stop:
                                self._write_debug_trace(
                                    trace_name,
                                    {
                                        "task": task,
                                        "video": video_file_name,
                                        "prompt": prompt,
                                        "start_second": start_second,
                                        "question_second": question_second,
                                        "stop_second": stop_second,
                                        "trace": trace,
                                        "final_raw": generated,
                                        "final_parsed": "Y",
                                        "fallback_used": False,
                                    },
                                )
                                return "Y"
                            continue
                    if task in MULTICHOICE_TASKS:
                        candidate = extract_choice_answer(generated, options)
                        if candidate and answer_allowed:
                            final_choice = candidate
                            if no_early_stop:
                                continue
                            self._write_debug_trace(
                                trace_name,
                                {
                                    "task": task,
                                    "video": video_file_name,
                                    "prompt": prompt,
                                    "start_second": start_second,
                                    "question_second": question_second,
                                    "stop_second": stop_second,
                                    "trace": trace,
                                    "final_raw": generated,
                                    "final_parsed": final_choice,
                                    "fallback_used": False,
                                },
                            )
                            return final_choice
                    elif task in YESNO_TASKS:
                        candidate = extract_yes_no(generated)
                        if candidate and answer_allowed:
                            final_yesno = candidate
                            if no_early_stop:
                                continue
                            self._write_debug_trace(
                                trace_name,
                                {
                                    "task": task,
                                    "video": video_file_name,
                                    "prompt": prompt,
                                    "start_second": start_second,
                                    "question_second": question_second,
                                    "stop_second": stop_second,
                                    "trace": trace,
                                    "final_raw": generated,
                                    "final_parsed": final_yesno,
                                    "fallback_used": False,
                                },
                            )
                            return final_yesno
                    elif task == "REC":
                        candidate = extract_count(generated)
                        if candidate and answer_allowed:
                            final_count = candidate

            current_mode = self._oracle_sense_at(float(second + 1), oracle_sense_intervals, forced_sense) or next_mode

        if task in MULTICHOICE_TASKS:
            if task == "ASI" and os.environ.get("OVO_STREAMO_ASI_ACCEPT_FROM_QUESTION", "0").strip() == "1":
                for step in reversed(trace):
                    if step.get("parsed_choice"):
                        final_choice = step.get("parsed_choice")
                        last_generated = step.get("generated", last_generated)
                        break
            parsed = final_choice or extract_choice_answer(last_generated, options)
            forced_timeout_used = False
            if parsed is None and os.environ.get("OVO_STREAMO_FORCE_FINAL_CHOICE_ON_TIMEOUT", "0").strip() == "1" and records:
                old_assistant = records[-1].get("assistant")
                records[-1]["assistant"] = None
                forced_generated = self._generate_turn(
                    self._build_window_messages(records, prompt),
                    forced_sense=forced_sense,
                    forced_tag=DISCOURSE_TOKENS[0],
                    include_sense=True,
                )
                records[-1]["assistant"] = old_assistant
                forced_parsed_turn = parse_stream_turn(forced_generated)
                forced_choice = extract_choice_answer(forced_generated, options)
                trace.append({
                    "ts": records[-1].get("ts"),
                    "frame_path": records[-1].get("frame_path"),
                    "question_injected": True,
                    "generated": forced_generated,
                    "sense": forced_parsed_turn["sense"],
                    "tag": forced_parsed_turn["tag"],
                    "text": forced_parsed_turn["text"],
                    "parsed_choice": forced_choice,
                    "parsed_yesno": None,
                    "parsed_count": None,
                    "forced_tag": DISCOURSE_TOKENS[0],
                    "forced_timeout": True,
                    "decode_debug": getattr(self, "_last_decode_debug", {}),
                })
                if forced_choice:
                    parsed = forced_choice
                    last_generated = forced_generated
                    forced_timeout_used = True
            fallback_used = parsed is None
            if parsed is None and not disable_fallback:
                parsed = "A"
            self._write_debug_trace(
                trace_name,
                {
                    "task": task,
                    "video": video_file_name,
                    "prompt": prompt,
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "final_parsed": parsed,
                    "fallback_used": fallback_used,
                    "forced_timeout_used": forced_timeout_used,
                },
            )
            return parsed
        if task in RESPONSE_STATE_TASKS:
            parsed = "Y" if response_state_seen else "N"
            self._write_debug_trace(
                trace_name,
                {
                    "task": task,
                    "video": video_file_name,
                    "prompt": prompt,
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "final_parsed": parsed,
                    "fallback_used": False,
                },
            )
            return parsed
        if task in YESNO_TASKS:
            parsed = final_yesno or extract_yes_no(last_generated)
            fallback_used = parsed is None
            if parsed is None and not disable_fallback:
                parsed = "N"
            self._write_debug_trace(
                trace_name,
                {
                    "task": task,
                    "video": video_file_name,
                    "prompt": prompt,
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "final_parsed": parsed,
                    "fallback_used": fallback_used,
                },
            )
            return parsed
        if task == "REC":
            parsed = final_count or extract_count(last_generated)
            fallback_used = parsed is None
            if parsed is None and not disable_fallback:
                parsed = "0"
            self._write_debug_trace(
                trace_name,
                {
                    "task": task,
                    "video": video_file_name,
                    "prompt": prompt,
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "final_parsed": parsed,
                    "fallback_used": fallback_used,
                },
            )
            return parsed
        parsed = strip_stream_markup(last_generated)
        self._write_debug_trace(
            trace_name,
            {
                "task": task,
                "video": video_file_name,
                "prompt": prompt,
                "start_second": start_second,
                "question_second": question_second,
                "stop_second": stop_second,
                "trace": trace,
                "final_raw": last_generated,
                "final_parsed": parsed,
                "fallback_used": False,
            },
        )
        return parsed

    def _inference_crr_sequential(
        self,
        max_chunk_path: str,
        prompt: str,
        ask_time: int,
        test_infos: list,
        trace_prefix: str | None = None,
        oracle_sense_intervals: list[tuple[float, float]] | None = None,
        oracle_force_start_seconds=None,
    ) -> dict:
        debug_flow = os.environ.get("OVO_STREAMO_DEBUG_CRR_FLOW", "0").strip() == "1"
        def crr_debug(message: str) -> None:
            if debug_flow:
                print(f"[crr-flow] {message}", flush=True)

        crr_debug(f"ENTER trace_prefix={trace_prefix} max_chunk_path={max_chunk_path}")
        crr_debug(f"ARGS ask_time={ask_time} test_infos={test_infos}")
        _, _, last_second = get_video_meta(max_chunk_path)
        crr_debug(f"VIDEO_META last_second={last_second}")
        eval_schedule: dict[int, list[int]] = {}
        responses: dict[int, str] = {}
        expected_answers: dict[int, str] = {}
        for i, ti in enumerate(test_infos):
            realtime = int(float(ti["realtime"]))
            expected_answers[i] = "Y" if int(ti.get("type", 1)) == 1 else "N"
            crr_debug(f"SCHEDULE_BUILD i={i} realtime={realtime} ask_time={ask_time}")
            if realtime < int(ask_time):
                responses[i] = "N"
                crr_debug(f"SCHEDULE_BUILD immediate responses[{i}]='N' because realtime < ask_time")
            else:
                eval_schedule.setdefault(realtime, []).append(i)
                crr_debug(f"SCHEDULE_BUILD eval_schedule[{realtime}]={eval_schedule[realtime]}")
        crr_debug(f"SCHEDULE_READY eval_schedule={eval_schedule} responses={responses}")
        if not eval_schedule:
            crr_debug(f"RETURN early_no_eval_schedule responses={responses}")
            return responses

        forced_sense = os.environ.get("OVO_STREAMO_FORCE_SENSE", "").strip().lower() or None
        if forced_sense not in {None, "hi", "low"}:
            raise ValueError("OVO_STREAMO_FORCE_SENSE must be unset, 'hi', or 'low'")
        if not self._oracle_event_control_enabled():
            oracle_sense_intervals = None
            oracle_force_start_seconds = None
        trace_jsonl = os.environ.get("OVO_STREAMO_TRACE_JSONL", "0").strip() == "1"
        log_every_step = os.environ.get("OVO_STREAMO_LOG_EVERY_STEP", "0").strip() == "1"
        no_early_stop = os.environ.get("OVO_STREAMO_NO_EARLY_STOP", "0").strip() == "1"
        use_explicit_yesno = os.environ.get("OVO_STREAMO_CRR_USE_EXPLICIT_YESNO", "0").strip() == "1"
        prequery_max_rounds = int(os.environ.get("OVO_STREAMO_CRR_PREQUERY_MAX_ROUNDS", "120"))
        crr_debug(
            "ENV "
            f"forced_sense={forced_sense} prequery_max_rounds={prequery_max_rounds} "
            f"trace_jsonl={trace_jsonl} log_every_step={log_every_step} no_early_stop={no_early_stop} "
            f"use_explicit_yesno={use_explicit_yesno}"
        )

        question_second = max(0.0, min(float(ask_time), float(last_second)))
        stop_second = min(float(last_second), float(max(eval_schedule)))
        start_second = max(0, int(question_second) - max(0, prequery_max_rounds))
        # Direct answers do not schedule start tags.
        force_start_seconds: list[float] = []
        forced_start_done: set[int] = set()
        crr_debug(
            "WINDOW "
            f"question_second={question_second} stop_second={stop_second} start_second={start_second} "
            f"prequery_max_rounds={prequery_max_rounds}"
        )

        question_injected = False
        response_seen = False
        latest_explicit_yesno: str | None = None
        initial_sense = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense)
        last_generated = f"{SENSE_HI if initial_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
        records: list[dict] = []
        trace: list[dict] = []
        stop_after_response = False
        current_mode = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense) or "low"
        crr_debug(
            "INIT "
            f"question_injected={question_injected} "
            f"response_seen={response_seen} last_generated={last_generated} current_mode={current_mode}"
        )

        for second in range(int(start_second), int(stop_second) + 1):
            second_mode = self._oracle_sense_at(float(second), oracle_sense_intervals, current_mode) or current_mode
            second_times = sample_times_for_second(second, second_mode, last_second)
            next_mode = second_mode
            crr_debug(
                f"ROUND_ENTER second={second} mode={current_mode} "
                f"times={second_times} start_second={start_second} stop_second={stop_second}"
            )
            for ts in second_times:
                if ts > stop_second:
                    crr_debug(f"ROUND_SKIP ts={ts} reason=outside_window")
                    continue
                turn_forced_sense = self._oracle_sense_at(ts, oracle_sense_intervals, forced_sense)

                prefix = ""
                if (not question_injected) and ts >= question_second:
                    question_injected = True
                    prefix = prompt
                    crr_debug(f"QUESTION_INJECT ts={ts} prompt={prompt[:300]}")
                else:
                    crr_debug(f"QUESTION_NOT_INJECTED ts={ts} question_injected={question_injected}")

                frame_path = extract_frame(max_chunk_path, ts)
                records.append({"ts": ts, "frame_path": frame_path, "assistant": None, "text_prefix": prefix})
                crr_debug(f"FRAME ts={ts} frame_path={frame_path} records_len={len(records)}")

                forced_tag = None
                if ts < question_second:
                    generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
                    crr_debug(f"FAST_FORWARD_PREQUERY generated={generated}")
                else:
                    pass
                    oracle_nonstart = self._oracle_event_control_enabled() and forced_tag is None
                    if oracle_nonstart:
                        generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
                        crr_debug(f"FAST_FORWARD_ORACLE_NONSTART generated={generated}")
                    else:
                        crr_debug(f"GENERATE_MODEL_BEFORE ts={ts} records_len={len(records)}")
                        generated = self._generate_turn(
                            self._build_window_messages(records, prompt),
                            forced_sense=turn_forced_sense,
                            forced_tag=forced_tag,
                            include_sense=True,
                        )
                        crr_debug(f"GENERATE_MODEL_AFTER ts={ts} generated={generated.replace(chr(10), ' ')[:500]}")

                records[-1]["assistant"] = generated
                last_generated = generated
                parsed_turn = parse_stream_turn(generated)
                if parsed_turn["sense"]:
                    next_mode = parse_sense(generated, default=next_mode)
                crr_debug(f"PARSED parsed_turn={parsed_turn} next_mode={next_mode}")
                has_response_text = parsed_turn["tag"] != DISCOURSE_TOKENS[-1] and bool(parsed_turn["text"])
                parsed_yesno = extract_yes_no(generated, invert_letters=_crr_invert_letters())
                if parsed_yesno in {"Y", "N"}:
                    latest_explicit_yesno = parsed_yesno
                if use_explicit_yesno:
                    response_seen = latest_explicit_yesno == "Y"
                else:
                    response_seen = response_seen or has_response_text
                crr_debug(
                    "RESPONSE_STATE "
                    f"has_response_text={has_response_text} parsed_yesno={parsed_yesno} "
                    f"latest_explicit_yesno={latest_explicit_yesno} response_seen={response_seen}"
                )

                trace.append({
                    "ts": ts,
                    "frame_path": frame_path,
                    "question_injected": bool(prefix),
                    "generated": generated,
                    "sense": parsed_turn["sense"],
                    "tag": parsed_turn["tag"],
                    "text": parsed_turn["text"],
                    "parsed_yesno": parsed_yesno,
                    "parsed_response_state": (
                        latest_explicit_yesno if use_explicit_yesno and latest_explicit_yesno in {"Y", "N"}
                        else "Y" if response_seen else "N"
                    ),
                    "forced_tag": forced_tag,
                    "expected_sensing_token": SENSE_HI if turn_forced_sense == "hi" else SENSE_LO if turn_forced_sense == "low" else None,
                    "expected_tag_token": forced_tag if forced_tag is not None else DISCOURSE_TOKENS[-1],
                    "expected_text_labels": [expected_answers[idx] for idx in eval_schedule.get(int(ts), [])],
                    "oracle_forced_sense": turn_forced_sense,
                    "oracle_sense_intervals": oracle_sense_intervals or [],
                    "oracle_force_start_seconds": force_start_seconds,
                    "decode_debug": getattr(self, "_last_decode_debug", {}),
                })
                crr_debug(f"TRACE_APPEND trace_len={len(trace)} latest_state={'Y' if response_seen else 'N'}")
                if log_every_step:
                    print(
                        "[stream-step] "
                        f"trace={trace_prefix} idx={len(trace) - 1} ts={ts:.1f} "
                        f"q={int(bool(prefix))} tag={parsed_turn['tag']} "
                        f"parsed={'Y' if response_seen else 'N'} "
                        f"generated={generated.replace(chr(10), ' ')[:220]}",
                        flush=True,
                    )
                if trace_jsonl:
                    self._append_debug_step(
                        trace_prefix,
                        {
                            "task": "CRR",
                            "video": max_chunk_path,
                            "prompt": prompt,
                            "start_second": start_second,
                            "question_second": question_second,
                            "stop_second": stop_second,
                            "latest_raw": generated,
                            "latest_parsed": "Y" if response_seen else "N",
                            **trace[-1],
                        },
                    )

                whole_second = int(ts)
                if whole_second in eval_schedule:
                    ans = (
                        latest_explicit_yesno
                        if use_explicit_yesno and latest_explicit_yesno in {"Y", "N"}
                        else "Y" if response_seen else "N"
                    )
                    crr_debug(f"EVAL_HIT whole_second={whole_second} ans={ans} idxs={eval_schedule[whole_second]}")
                    for idx in eval_schedule.pop(whole_second):
                        responses[idx] = ans
                        expected = expected_answers.get(idx)
                        if response_seen:
                            stop_after_response = True
                        crr_debug(f"RESPONSE_SET responses[{idx}]={ans} expected={expected}")
                    crr_debug(f"EVAL_AFTER_POP eval_schedule={eval_schedule} responses={responses}")
                if stop_after_response and not no_early_stop:
                    crr_debug("BREAK_INNER reason=response_seen_and_early_stop")
                    break
                if not eval_schedule:
                    crr_debug("BREAK_INNER reason=eval_schedule_empty")
                    break

            current_mode = self._oracle_sense_at(float(second + 1), oracle_sense_intervals, forced_sense) or next_mode
            crr_debug(f"ROUND_EXIT second={second} next_mode={next_mode} current_mode={current_mode}")
            if (stop_after_response and not no_early_stop) or not eval_schedule:
                crr_debug(
                    "BREAK_OUTER "
                    f"stop_after_response={stop_after_response} no_early_stop={no_early_stop} "
                    f"eval_schedule_empty={not bool(eval_schedule)}"
                )
                break

        if eval_schedule:
            ans = (
                latest_explicit_yesno
                if use_explicit_yesno and latest_explicit_yesno in {"Y", "N"}
                else "Y" if response_seen else "N"
            )
            crr_debug(f"FILL_REMAINING ans={ans} remaining_eval_schedule={eval_schedule}")
            for idxs in eval_schedule.values():
                for idx in idxs:
                    responses[idx] = ans
                    crr_debug(f"FILL_RESPONSE responses[{idx}]={ans}")
        if trace_prefix:
            crr_debug(f"WRITE_DEBUG_TRACE trace_prefix={trace_prefix} trace_len={len(trace)} responses={responses}")
            self._write_debug_trace(
                trace_prefix,
                {
                    "task": "CRR",
                    "video": max_chunk_path,
                    "prompt": prompt,
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "responses": responses,
                    "fallback_used": False,
                },
            )
        crr_debug(f"RETURN responses={responses}")
        return responses

    def _inference_rec_sequential(
        self,
        max_chunk_path: str,
        prompt: str,
        question_second: int,
        test_infos: list,
        trace_prefix: str | None = None,
        rec_annotation: dict | None = None,
        oracle_sense_intervals: list[tuple[float, float]] | None = None,
        oracle_force_start_seconds=None,
    ) -> dict:
        _, _, last_second = get_video_meta(max_chunk_path)
        eval_schedule: dict[int, list[int]] = {}
        expected_labels: list[dict] = []
        chunk_file_boundaries = rec_chunk_file_boundaries(max_chunk_path)
        occurrence_boundaries = rec_occurrence_boundaries(rec_annotation)
        for i, ti in enumerate(test_infos):
            eval_schedule.setdefault(int(float(ti["realtime"])), []).append(i)
            expected_count = ti.get("count")
            expected_labels.append(
                {
                    "idx": i,
                    "realtime": ti.get("realtime"),
                    "expected_count": expected_count,
                    "expected_response": None if expected_count is None else str(expected_count),
                }
            )
        if not eval_schedule:
            return {}

        forced_sense = os.environ.get("OVO_STREAMO_FORCE_SENSE", "").strip().lower() or None
        if forced_sense not in {None, "hi", "low"}:
            raise ValueError("OVO_STREAMO_FORCE_SENSE must be unset, 'hi', or 'low'")
        if not self._oracle_event_control_enabled():
            oracle_sense_intervals = None
            oracle_force_start_seconds = None
        model_prequery = os.environ.get("OVO_STREAMO_MODEL_PREQUERY", "0").strip() == "1"
        trace_jsonl = os.environ.get("OVO_STREAMO_TRACE_JSONL", "0").strip() == "1"
        log_every_step = os.environ.get("OVO_STREAMO_LOG_EVERY_STEP", "0").strip() == "1"
        disable_rec_window = os.environ.get("OVO_STREAMO_REC_DISABLE_WINDOW", "1").strip() == "1"

        question_second = max(0.0, min(float(question_second), float(last_second)))
        stop_second = min(float(last_second), float(max(eval_schedule)))
        start_second = question_second if bool(int(getattr(self.args, "streamo_start_at_query", 1))) else 0.0
        # Direct answers do not schedule start tags.
        force_start_seconds: list[float] = []
        forced_start_done: set[int] = set()

        responses: dict[int, str] = {}
        current_mode = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense) or "low"
        question_injected = False
        initial_sense = self._oracle_sense_at(start_second, oracle_sense_intervals, forced_sense)
        last_generated = f"{SENSE_HI if initial_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
        last_count = None
        records: list[dict] = []
        trace: list[dict] = []

        for second in range(int(start_second), int(stop_second) + 1):
            second_mode = self._oracle_sense_at(float(second), oracle_sense_intervals, current_mode) or current_mode
            second_times = sample_times_for_second(second, second_mode, last_second)
            next_mode = second_mode
            for ts in second_times:
                if ts < start_second or ts > stop_second:
                    continue
                turn_forced_sense = self._oracle_sense_at(ts, oracle_sense_intervals, forced_sense)
                prefix = ""
                if not question_injected and ts >= question_second:
                    question_injected = True
                    prefix = prompt

                frame_path = extract_frame(max_chunk_path, ts)
                records.append({"ts": ts, "frame_path": frame_path, "assistant": None, "text_prefix": prefix})

                forced_tag = None
                if not question_injected and not model_prequery:
                    generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
                else:
                    pass
                    oracle_nonstart = self._oracle_event_control_enabled() and forced_tag is None
                    if oracle_nonstart:
                        generated = f"{SENSE_HI if turn_forced_sense == 'hi' else SENSE_LO} {DISCOURSE_TOKENS[-1]}"
                    else:
                        old_max_rounds = getattr(self.args, "max_rounds", 48)
                        if disable_rec_window:
                            self.args.max_rounds = max(int(old_max_rounds), len(records))
                        try:
                            generated = self._generate_turn(
                                self._build_window_messages(records, prompt),
                                forced_sense=turn_forced_sense,
                                forced_tag=forced_tag,
                                include_sense=True,
                            )
                        finally:
                            if disable_rec_window:
                                self.args.max_rounds = old_max_rounds

                records[-1]["assistant"] = generated
                last_generated = generated
                parsed_turn = parse_stream_turn(generated)
                if parsed_turn["sense"]:
                    next_mode = parse_sense(generated, default=next_mode)
                parsed_count = extract_count(generated)
                if parsed_count is not None:
                    last_count = parsed_count

                whole_second = int(ts)
                expected_at_this_second = []
                for idx in eval_schedule.get(whole_second, []):
                    expected = expected_labels[idx]["expected_response"]
                    predicted = None if last_count is None else str(last_count)
                    expected_at_this_second.append(
                        {
                            **expected_labels[idx],
                            "predicted_response": predicted,
                            "correct": predicted == expected,
                        }
                    )

                trace.append({
                    "ts": ts,
                    "frame_path": frame_path,
                    "question_injected": question_injected,
                    "generated": generated,
                    "sense": parsed_turn["sense"],
                    "tag": parsed_turn["tag"],
                    "text": parsed_turn["text"],
                    "parsed_count": last_count,
                    "expected_at_this_second": expected_at_this_second,
                    "forced_tag": forced_tag,
                    "expected_sensing_token": SENSE_HI if turn_forced_sense == "hi" else SENSE_LO if turn_forced_sense == "low" else None,
                    "expected_tag_token": forced_tag if forced_tag is not None else DISCOURSE_TOKENS[-1],
                    "expected_text_labels": [item["expected_response"] for item in expected_at_this_second],
                    "oracle_forced_sense": turn_forced_sense,
                    "oracle_sense_intervals": oracle_sense_intervals or [],
                    "oracle_force_start_seconds": force_start_seconds,
                    "decode_debug": getattr(self, "_last_decode_debug", {}),
                })
                if log_every_step:
                    print(
                        "[stream-step] "
                        f"trace={trace_prefix} idx={len(trace) - 1} ts={ts:.1f} "
                        f"q={int(question_injected)} tag={parsed_turn['tag']} "
                        f"parsed={last_count} generated={generated.replace(chr(10), ' ')[:220]}",
                        flush=True,
                    )
                if trace_jsonl:
                    self._append_debug_step(
                        trace_prefix,
                        {
                            "task": "REC",
                            "video": max_chunk_path,
                            "prompt": prompt,
                            "chunk_file_boundaries": chunk_file_boundaries,
                            "occurrence_boundaries": occurrence_boundaries,
                            "count_reset_policy": "do_not_reset_between_chunk_files; OVO REC chunk files are cumulative prefixes and labels are cumulative counts.",
                            "start_second": start_second,
                            "question_second": question_second,
                            "stop_second": stop_second,
                            "latest_raw": generated,
                            "latest_parsed": last_count,
                            **trace[-1],
                        },
                    )

                if whole_second in eval_schedule:
                    for idx in eval_schedule.pop(whole_second):
                        responses[idx] = last_count
                if not eval_schedule:
                    break
            current_mode = self._oracle_sense_at(float(second + 1), oracle_sense_intervals, forced_sense) or next_mode
            if not eval_schedule:
                break

        if eval_schedule:
            for idxs in eval_schedule.values():
                for idx in idxs:
                    responses[idx] = last_count
        if trace_prefix:
            self._write_debug_trace(
                trace_prefix,
                {
                    "task": "REC",
                    "video": max_chunk_path,
                    "prompt": prompt,
                    "chunk_file_boundaries": chunk_file_boundaries,
                    "occurrence_boundaries": occurrence_boundaries,
                    "count_reset_policy": "do_not_reset_between_chunk_files; OVO REC chunk files are cumulative prefixes and labels are cumulative counts.",
                    "start_second": start_second,
                    "question_second": question_second,
                    "stop_second": stop_second,
                    "trace": trace,
                    "final_raw": last_generated,
                    "responses": responses,
                    "test_info": test_infos,
                    "expected_labels": [
                        {
                            **label,
                            "predicted_response": None if responses.get(label["idx"]) is None else str(responses.get(label["idx"])),
                            "correct": (None if responses.get(label["idx"]) is None else str(responses.get(label["idx"]))) == label["expected_response"],
                        }
                        for label in expected_labels
                    ],
                    "fallback_used": False,
                },
            )
        return responses

    def backward_question_second(self, task: str, last_second: int, realtime: float | None = None) -> float:
        if task == "ASI" and os.environ.get("OVO_STREAMO_ASI_QUERY_STYLE", "").strip().lower() in {"streamo", "streamo_repo", "official_repo"}:
            upper = int(realtime if realtime is not None else last_second)
            return float(random.randint(0, max(0, upper)))
        # Use the annotation's `realtime` field (the moment the question becomes
        # valid in the video). Fall back to last_second only if not provided.
        if realtime is not None:
            return float(realtime)
        # ASI keeps the legacy randomized fallback when `realtime` is missing.
        return float(random.randint(0, max(0, last_second))) if task == "ASI" else float(last_second)

    def realtime_question_second(self, task: str, last_second: int, realtime: float | None = None) -> float:
        if realtime is not None:
            return float(realtime)
        return float(last_second)

    def answer_wait_start_second(
        self,
        task: str,
        last_second: int,
        question_second: float,
        stop_second: float | None,
    ) -> float:
        del task, last_second
        return float(question_second if stop_second is None else min(float(question_second), float(stop_second)))

    def target_window_seconds(self, target_second: float | None, last_second: int) -> tuple[float | None, float | None]:
        before_env = os.environ.get("OVO_STREAMO_TARGET_WINDOW_BEFORE_SECONDS", "").strip()
        after_env = os.environ.get("OVO_STREAMO_TARGET_WINDOW_AFTER_SECONDS", "").strip()
        if not before_env and not after_env:
            return None, None
        if target_second is None:
            return None, None
        before = max(0.0, float(before_env or 0.0))
        after = max(0.0, float(after_env or 0.0))
        target = max(0.0, min(float(target_second), float(last_second)))
        start_second = max(0.0, target - before)
        stop_second = min(float(last_second), target + after)
        return start_second, stop_second

    @staticmethod
    def apply_start_stop_to_question(question_second: float, start_second: float | None, stop_second: float | None) -> float:
        if start_second is None or stop_second is None:
            return float(question_second)
        return max(float(start_second), min(float(question_second), float(stop_second)))

    def eval(self, anno, task_list, mode="offline"):
        backward_results = []
        realtime_results = []
        forward_results = []
        result_path = os.path.join(
            self.args.result_dir,
            self.args.model,
            f"{self.args.model}_{'_'.join(task_list)}_{mode}_1.json",
        )
        if self.args.save_results and os.path.exists(result_path):
            with open(result_path, "r", encoding="utf-8") as f:
                previous = json.load(f)
            backward_results = previous.get("backward", [])
            realtime_results = previous.get("realtime", [])
            forward_results = previous.get("forward", [])
            print(
                "[ovobench] resume "
                f"backward={len(backward_results)} realtime={len(realtime_results)} "
                f"forward={len(forward_results)} from {result_path}",
                flush=True,
            )

        backward_done = {(row.get("task"), row.get("id")) for row in backward_results}
        realtime_done = {(row.get("task"), row.get("id")) for row in realtime_results}
        forward_done = {(row.get("task"), row.get("id")) for row in forward_results}

        def _run(
            chunk_path,
            prompt,
            question_second,
            task="",
            options=None,
            stop_second=None,
            start_second=None,
            trace_name=None,
            answer_wait_start_second=None,
            oracle_sense_intervals=None,
            oracle_force_start_seconds=None,
            expected_text_label=None,
        ):
            try:
                assert os.path.exists(chunk_path), f"Missing chunk: {chunk_path}"
                return self.inference(
                    chunk_path,
                    prompt,
                    question_second,
                    task=task,
                    options=options,
                    stop_second=stop_second,
                    start_second=start_second,
                    trace_name=trace_name,
                    answer_wait_start_second=answer_wait_start_second,
                    oracle_sense_intervals=oracle_sense_intervals,
                    oracle_force_start_seconds=oracle_force_start_seconds,
                    expected_text_label=expected_text_label,
                )
            except Exception as e:
                print(f"Error on {chunk_path}: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None

        def _as_optional_float(value) -> float | None:
            if value is None:
                return None
            value = str(value).strip()
            if not value:
                return None
            return float(value)

        def _realtime_source_path(anno_row: dict) -> str | None:
            source_path = anno_row.get('video')
            if not source_path:
                return None
            if os.path.isabs(source_path) and os.path.exists(source_path):
                return source_path
            candidate = os.path.join(self.args.video_dir, source_path)
            if os.path.exists(candidate):
                return candidate
            if os.path.exists(source_path):
                return source_path
            return None
        def _start_at_query_enabled() -> bool:
            return bool(int(getattr(self.args, "streamo_start_at_query", 1)))

        def _oracle_point_interval(target_second: float, last_second: int) -> tuple[list[tuple[float, float]], list[float]]:
            if not self._oracle_event_control_enabled():
                return [], []
            before = max(0.0, float(os.environ.get("OVO_STREAMO_ORACLE_EVENT_WINDOW_BEFORE_SECONDS", "5")))
            after = max(0.0, float(os.environ.get("OVO_STREAMO_ORACLE_EVENT_WINDOW_AFTER_SECONDS", "0")))
            target = max(0.0, min(float(target_second), float(last_second)))
            start = max(0.0, target - before)
            end = min(float(last_second), target + after)
            return [(start, end)], []

        def _oracle_span_intervals(starts, ends, last_second: int) -> tuple[list[tuple[float, float]], list[float]]:
            if not self._oracle_event_control_enabled():
                return [], []
            intervals: list[tuple[float, float]] = []
            for start, end in zip(starts or [], ends or []):
                start_f = max(0.0, min(float(start), float(last_second)))
                end_f = max(start_f, min(float(end), float(last_second)))
                intervals.append((start_f, end_f))
            return intervals, []

        if anno.get("backward"):
            total = len(anno["backward"])
            for n_done, _anno_ in enumerate(anno["backward"], start=1):
                id_ = _anno_["id"]
                task = _anno_["task"]
                if (task, id_) in backward_done:
                    print(f"[ovobench] backward skip task={task} id={id_}", flush=True)
                    continue
                print(f"[ovobench] backward {n_done}/{total} task={task} id={id_}", flush=True)
                prompt = self.build_prompt(task, _anno_["question"], _anno_["options"], None, None)
                chunk_path = os.path.join(self.args.chunked_dir, f"{id_}.mp4")
                run_path = chunk_path
                source_path = None
                if int(getattr(self.args, "streamo_use_source_for_backward", 1)):
                    source_path = _realtime_source_path(_anno_)
                    if source_path:
                        run_path = source_path
                    else:
                        print(
                            "[ovobench] backward source missing; falling back to clipped chunk "
                            f"task={task} id={id_} source={_anno_.get('video')}",
                            flush=True,
                        )
                if not os.path.exists(run_path):
                    print(
                        "[ovobench] backward video missing; recording null response "
                        f"task={task} id={id_} path={run_path}",
                        flush=True,
                    )
                    backward_results.append({
                        "id": id_, "video": _anno_["video"], "task": task,
                        "question": _anno_["question"], "response": None,
                        "ground_truth": chr(65 + _anno_["gt"])
                    })
                    self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)
                    continue
                try:
                    _, _, last_second = get_video_meta(run_path)
                except Exception as exc:
                    print(
                        "[ovobench] backward video unreadable; recording null response "
                        f"task={task} id={id_} path={run_path} error={exc}",
                        flush=True,
                    )
                    backward_results.append({
                        "id": id_, "video": _anno_["video"], "task": task,
                        "question": _anno_["question"], "response": None,
                        "ground_truth": chr(65 + _anno_["gt"])
                    })
                    self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)
                    continue
                target_second = float(_anno_.get("realtime", last_second))
                start_second, stop_second = self.target_window_seconds(target_second, last_second)
                if start_second is None and stop_second is None:
                    pre_context = _as_optional_float(getattr(self.args, "streamo_backward_pre_context_seconds", None))
                    if pre_context is None:
                        pre_context = 0.0 if _start_at_query_enabled() else float(getattr(self.args, "max_rounds", 30))
                    wait_seconds = _as_optional_float(getattr(self.args, "streamo_backward_answer_wait_seconds", None))
                    if wait_seconds is None:
                        wait_seconds = 10.0
                    start_second = max(0.0, target_second - max(0.0, pre_context))
                    stop_second = min(float(last_second), target_second + max(0.0, wait_seconds))
                question_second = self.backward_question_second(task, last_second, realtime=target_second)
                question_second = self.apply_start_stop_to_question(question_second, start_second, stop_second)
                if _start_at_query_enabled() and start_second is None and stop_second is None:
                    start_second = min(float(question_second), float(last_second))
                answer_wait_start_second = self.answer_wait_start_second(
                    task,
                    last_second,
                    question_second,
                    stop_second,
                )
                oracle_sense_intervals, oracle_force_start_seconds = _oracle_point_interval(target_second, last_second)
                expected_text_label = chr(65 + _anno_["gt"])
                response = _run(
                    run_path,
                    prompt,
                    question_second,
                    task=task,
                    options=_anno_.get("options"),
                    stop_second=stop_second,
                    start_second=start_second,
                    trace_name=f"backward_{task}_{id_}",
                    answer_wait_start_second=(answer_wait_start_second if (task == "ASI" and os.environ.get("OVO_STREAMO_ASI_ACCEPT_FROM_QUESTION", "0").strip() == "1") else (target_second if start_second is not None else answer_wait_start_second)),
                    oracle_sense_intervals=oracle_sense_intervals,
                    oracle_force_start_seconds=oracle_force_start_seconds,
                    expected_text_label=expected_text_label,
                )
                backward_results.append({
                    "id": id_, "video": _anno_["video"], "task": task,
                    "question": _anno_["question"], "response": response,
                    "ground_truth": chr(65 + _anno_["gt"])
                })
                self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)

        if anno.get("realtime"):
            total = len(anno["realtime"])
            for n_done, _anno_ in enumerate(anno["realtime"], start=1):
                id_ = _anno_["id"]
                task = _anno_["task"]
                if (task, id_) in realtime_done:
                    print(f"[ovobench] realtime skip task={task} id={id_}", flush=True)
                    continue
                print(f"[ovobench] realtime {n_done}/{total} task={task} id={id_}", flush=True)
                prompt = self.build_prompt(task, _anno_["question"], _anno_["options"], None, None)
                chunk_path = os.path.join(self.args.chunked_dir, f"{id_}.mp4")
                run_path = chunk_path
                source_path = None
                if int(getattr(self.args, "streamo_use_source_for_realtime", 1)):
                    source_path = _realtime_source_path(_anno_)
                    if source_path:
                        run_path = source_path
                    else:
                        print(
                            "[ovobench] realtime source missing; falling back to clipped chunk "
                            f"task={task} id={id_} source={_anno_.get('video')}",
                            flush=True,
                        )
                if not os.path.exists(run_path):
                    print(
                        "[ovobench] realtime video missing; recording null response "
                        f"task={task} id={id_} path={run_path}",
                        flush=True,
                    )
                    realtime_results.append({
                        "id": id_, "video": _anno_["video"], "task": task,
                        "question": _anno_["question"], "response": None,
                        "ground_truth": chr(65 + _anno_["gt"])
                    })
                    self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)
                    continue
                try:
                    _, _, last_second = get_video_meta(run_path)
                except Exception as exc:
                    print(
                        "[ovobench] realtime video unreadable; recording null response "
                        f"task={task} id={id_} path={run_path} error={exc}",
                        flush=True,
                    )
                    realtime_results.append({
                        "id": id_, "video": _anno_["video"], "task": task,
                        "question": _anno_["question"], "response": None,
                        "ground_truth": chr(65 + _anno_["gt"])
                    })
                    self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)
                    continue
                target_second = float(_anno_.get("realtime", last_second))
                if source_path and int(getattr(self.args, "streamo_realtime_use_chunk_endpoint", 0)):
                    try:
                        _, _, chunk_last_second = get_video_meta(chunk_path)
                        target_second = float(chunk_last_second)
                    except Exception as exc:
                        print(
                            "[ovobench] realtime chunk endpoint unavailable; using annotation realtime "
                            f"task={task} id={id_} chunk={chunk_path} error={exc}",
                            flush=True,
                        )
                start_second, stop_second = self.target_window_seconds(target_second, last_second)
                if source_path and start_second is None and stop_second is None:
                    pre_context = _as_optional_float(getattr(self.args, "streamo_realtime_pre_context_seconds", None))
                    if pre_context is None:
                        pre_context = 0.0 if _start_at_query_enabled() else float(getattr(self.args, "max_rounds", 30))
                    wait_seconds = _as_optional_float(getattr(self.args, "streamo_realtime_answer_wait_seconds", None))
                    if wait_seconds is None:
                        wait_seconds = 8.0
                    start_second = max(0.0, target_second - max(0.0, pre_context))
                    stop_second = min(float(last_second), target_second + max(0.0, wait_seconds))
                question_second = self.realtime_question_second(task, last_second, realtime=target_second)
                question_second = self.apply_start_stop_to_question(question_second, start_second, stop_second)
                if _start_at_query_enabled() and start_second is None and stop_second is None:
                    start_second = min(float(question_second), float(last_second))
                oracle_sense_intervals, oracle_force_start_seconds = _oracle_point_interval(target_second, last_second)
                expected_text_label = chr(65 + _anno_["gt"])
                response = _run(
                    run_path,
                    prompt,
                    question_second,
                    task=task,
                    options=_anno_.get("options"),
                    stop_second=stop_second,
                    start_second=start_second,
                    trace_name=f"realtime_{task}_{id_}",
                    answer_wait_start_second=self.answer_wait_start_second(
                        task,
                        last_second,
                        question_second,
                        stop_second,
                    ),
                    oracle_sense_intervals=oracle_sense_intervals,
                    oracle_force_start_seconds=oracle_force_start_seconds,
                    expected_text_label=expected_text_label,
                )
                realtime_results.append({
                    "id": id_, "video": _anno_["video"], "task": task,
                    "question": _anno_["question"], "response": response,
                    "ground_truth": chr(65 + _anno_["gt"])
                })
                self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)

        if anno.get("forward"):
            total = len(anno["forward"])
            for n_done, _anno_ in enumerate(anno["forward"], start=1):
                id_ = _anno_["id"]
                task = _anno_["task"]
                if (task, id_) in forward_done:
                    print(f"[ovobench] forward skip task={task} id={id_}", flush=True)
                    continue
                print(
                    f"[ovobench] forward {n_done}/{total} task={task} id={id_} "
                    f"subtests={len(_anno_.get('test_info', []))}",
                    flush=True,
                )

                if task == "CRR":
                    prompt = self.build_prompt(task, None, None, _anno_, 0)
                    ask_time = int(_anno_.get("ask_time", 0))
                    infos_sorted = sorted(enumerate(_anno_["test_info"]), key=lambda x: x[1]["realtime"])
                    max_i, _ = infos_sorted[-1]
                    max_chunk_i = int(_anno_["test_info"][max_i].get("_orig_test_index", max_i))
                    max_chunk = os.path.join(self.args.chunked_dir, f"{id_}_{max_chunk_i}.mp4")
                    try:
                        assert os.path.exists(max_chunk), f"Missing chunk: {max_chunk}"
                        oracle_sense_intervals, oracle_force_start_seconds = _oracle_span_intervals(
                            [_anno_.get("ask_time", ask_time)],
                            [_anno_.get("clue_time", ask_time)],
                            get_video_meta(max_chunk)[2],
                        )
                        resps = self._inference_crr_sequential(
                            max_chunk,
                            prompt,
                            ask_time,
                            _anno_["test_info"],
                            trace_prefix=f"forward_CRR_{id_}",
                            oracle_sense_intervals=oracle_sense_intervals,
                            oracle_force_start_seconds=oracle_force_start_seconds,
                        )
                        for orig_i, resp in resps.items():
                            _anno_["test_info"][orig_i]["response"] = resp
                    except Exception as e:
                        print(f"Error on CRR {id_}: {e}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        for i in range(len(_anno_["test_info"])):
                            _anno_["test_info"][i]["response"] = None

                elif task == "REC":
                    prompt = self.build_prompt(task, None, None, _anno_, 0)
                    start_times = _anno_.get("start_times", [0])
                    question_second = max(0, int(start_times[0]) - 3)
                    infos_sorted = sorted(enumerate(_anno_["test_info"]), key=lambda x: x[1]["realtime"])
                    max_i, _ = infos_sorted[-1]
                    max_chunk_i = int(_anno_["test_info"][max_i].get("_orig_test_index", max_i))
                    max_chunk = os.path.join(self.args.chunked_dir, f"{id_}_{max_chunk_i}.mp4")
                    try:
                        assert os.path.exists(max_chunk), f"Missing chunk: {max_chunk}"
                        oracle_sense_intervals, oracle_force_start_seconds = _oracle_span_intervals(
                            _anno_.get("start_times", []),
                            _anno_.get("end_times", []),
                            get_video_meta(max_chunk)[2],
                        )
                        resps = self._inference_rec_sequential(
                            max_chunk,
                            prompt,
                            question_second,
                            _anno_["test_info"],
                            trace_prefix=f"forward_REC_{id_}",
                            rec_annotation=_anno_,
                            oracle_sense_intervals=oracle_sense_intervals,
                            oracle_force_start_seconds=oracle_force_start_seconds,
                        )
                        for orig_i, resp in resps.items():
                            _anno_["test_info"][orig_i]["response"] = resp
                    except Exception as e:
                        print(f"Error on REC {id_}: {e}")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        for i in range(len(_anno_["test_info"])):
                            _anno_["test_info"][i]["response"] = None

                else:
                    all_steps = _anno_.get("all_steps", [])
                    start_times_list = _anno_.get("start_time", [])
                    for i, ti in enumerate(_anno_["test_info"]):
                        expected_text_label = ti.get("response")
                        prompt = self.build_prompt(task, None, None, _anno_, i)
                        chunk_i = int(ti.get("_orig_test_index", i))
                        chunk_path = os.path.join(self.args.chunked_dir, f"{id_}_{chunk_i}.mp4")
                        step_text = ti.get("step", "")
                        try:
                            step_idx = all_steps.index(step_text)
                            step_start_time = int(start_times_list[step_idx])
                        except (ValueError, IndexError):
                            step_start_time = 0
                        if not os.path.exists(chunk_path):
                            print(
                                "[ovobench] forward video missing; recording null response "
                                f"task={task} id={id_} index={i} path={chunk_path}",
                                flush=True,
                            )
                            _anno_["test_info"][i]["response"] = None
                            continue
                        try:
                            _, _, last_second = get_video_meta(chunk_path)
                        except Exception as exc:
                            print(
                                "[ovobench] forward video unreadable; recording null response "
                                f"task={task} id={id_} index={i} path={chunk_path} error={exc}",
                                flush=True,
                            )
                            _anno_["test_info"][i]["response"] = None
                            continue
                        target_second = float(ti["realtime"])
                        start_second, stop_second = self.target_window_seconds(target_second, last_second)
                        question_second = self.apply_start_stop_to_question(step_start_time, start_second, stop_second)
                        try:
                            step_idx = all_steps.index(step_text)
                            step_end_time = _anno_.get("end_time", [])[step_idx]
                        except (ValueError, IndexError):
                            step_end_time = step_start_time
                        oracle_sense_intervals: list[tuple[float, float]] = []
                        oracle_force_start_seconds: list[float] = []
                        if self._oracle_event_control_enabled() and int(ti.get("type", 1)) == 1 and float(step_start_time) <= target_second:
                            interval_end = min(float(step_end_time), target_second, float(last_second))
                            oracle_sense_intervals, oracle_force_start_seconds = _oracle_span_intervals(
                                [step_start_time],
                                [interval_end],
                                last_second,
                            )
                        response = _run(
                            chunk_path,
                            prompt,
                            question_second,
                            task=task,
                            stop_second=stop_second if stop_second is not None else target_second,
                            start_second=start_second,
                            trace_name=f"forward_{task}_{id_}_{i}",
                            answer_wait_start_second=question_second,
                            oracle_sense_intervals=oracle_sense_intervals,
                            oracle_force_start_seconds=oracle_force_start_seconds,
                            expected_text_label=expected_text_label,
                        )
                        _anno_["test_info"][i]["response"] = response

                forward_results.append(_anno_)
                self._save_partial(task_list, mode, backward_results, realtime_results, forward_results)
