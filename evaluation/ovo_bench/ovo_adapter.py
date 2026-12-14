"""OVO-Bench adapter for the StreamODA Qwen3.5 checkpoints.

The OVO-Bench protocol is the one of the base evaluator (algorithm/inference of this repository, seen here as
root/streamoadaptive2.0/evaluation/ovo_bench): it decides when the question arrives, which frames are shown, how the
window slides, which answer counts and how it is scored. This file replaces only what depends on the model:

  1. loading   base model + checkpoint weights exactly as the held-out panel evaluation does
               (build_tools in training/panel/eval_panel.py), then every tensor is compared with the file;
  2. encoding  every window is encoded by the trainer's own template (swift qwen3_5_vl, train mode), one turn at
               a time: user turn "<T.N seconds><image>[\\nquestion]", no system prompt;
  3. decoding  sensing token (free, or forced for the always-HIGH control), a space, then greedy text, the same
               rules as the base decoder and eval_panel.py;
  4. history   an answer is written back as "<sense> <|start|> text", the format the model is trained on. The base
               evaluator was written for checkpoints without <|start|> and strips it from the history.

Read-only on the videos, the weights and the base evaluator's files.
"""
import importlib.util
import json
import os
import re

import torch

from models import StreamoAdaptive2Qwen25 as adapter
from models import StreamoQwen35 as base

SENSE_HI, SENSE_LO, SILENCE, START = "<|sense_hi|>", "<|sense_lo|>", "<|silence|>", "<|start|>"
DUMMY = f"{SENSE_HI} {SILENCE}"
TS_RE = re.compile(r"^<\d+\.\d seconds>$")
FrameworkEvalClass = adapter.EvalStreamoAdaptive2Qwen25


def load_eval_panel():
    """Load the panel encoder by path without changing the module search path."""
    path = os.environ["STREAMODA_EVAL_PANEL"]
    spec = importlib.util.spec_from_file_location("eval_panel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_messages(messages):
    """Window messages of the base evaluator -> turns {ts, frame, after, assistant}. Refuses anything it does not know."""
    turns = []
    for m in messages:
        role, c = m["role"], m["content"]
        if role == "system":
            if c:
                raise RuntimeError("a system prompt was requested; the StreamODA Qwen3.5 models were trained without one")
        elif role == "user":
            ok = (isinstance(c, list) and len(c) == 3 and c[0].get("type") == "text" and c[1].get("type") == "image"
                  and c[2].get("type") == "text" and TS_RE.match(c[0]["text"]) and isinstance(c[1]["image"], str))
            if not ok:
                raise RuntimeError(f"unexpected user turn: {str(c)[:200]}")
            if turns and turns[-1]["assistant"] is None:
                raise RuntimeError("two user turns in a row")
            turns.append({"ts": c[0]["text"], "frame": c[1]["image"], "after": c[2]["text"], "assistant": None})
        elif role == "assistant":
            if not turns or turns[-1]["assistant"] is not None or not isinstance(c, str):
                raise RuntimeError("assistant turn without a user turn before it")
            turns[-1]["assistant"] = c
        else:
            raise RuntimeError(f"unexpected role {role}")
    return turns


class TrainerEncoder:
    """Token ids and pixel rows of a window, from the trainer's template, cached per frame and per turn text."""

    def __init__(self, tok, template, ids):
        self.tok, self.template, self.ids = tok, template, ids
        self.tail = tok.encode("<|im_start|>assistant\n")
        self.dummy = tok.encode(DUMMY) + [ids["im_end"]]
        self.vs, self.ve = tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids("<|vision_end|>")
        self.frames, self.texts, self.replies = {}, {}, {}
        self.template_calls = 0

    def full(self, turns):
        """Reference path: the whole window through the trainer's template in one call."""
        messages, images = [], []
        for t in turns:
            messages.append({"role": "user", "content": f"{t['ts']}<image>{t['after']}"})
            messages.append({"role": "assistant", "content": DUMMY if t["assistant"] is None else t["assistant"]})
            images.append(t["frame"])
        enc = self.template.encode({"messages": messages, "images": images})
        self.template_calls += 1
        return list(enc["input_ids"]), enc["pixel_values"], enc["image_grid_thw"]

    def _one(self, t):
        ids, px, grid = self.full([dict(t, assistant=None)])
        starts = [i for i, x in enumerate(ids) if x == self.ids["im_start"]]
        assert len(starts) == 2 and starts[0] == 0, (starts, len(ids))
        a0 = starts[1]
        assert ids[a0:a0 + len(self.tail)] == self.tail and ids[a0 + len(self.tail):] == self.dummy, "unexpected template tail"
        seg = ids[:a0 + len(self.tail)]
        # the trainer's template writes each frame as <|vision_start|>x2, image pads, <|vision_end|>x2;
        # whatever it writes is kept as one block: first vision start to last vision end
        v0, v1 = seg.index(self.vs), len(seg) - 1 - seg[::-1].index(self.ve)
        block = set(seg[v0:v1 + 1])
        assert len(block) == 3 and {self.vs, self.ve} < block, "unexpected tokens inside the frame block"
        assert not (block & set(seg[:v0])) and not (block & set(seg[v1 + 1:])), "frame tokens outside the frame block"
        assert len(grid) == 1 and int(grid[0][0] * grid[0][1] * grid[0][2]) == px.shape[0]
        return seg[:v0], seg[v0:v1 + 1], seg[v1 + 1:], px, grid[0]

    def segment(self, t):
        frame, text = self.frames.get(t["frame"]), self.texts.get((t["ts"], t["after"]))
        if frame is None or text is None:
            head, vision, tail, px, grid = self._one(t)
            if frame is None:
                frame = self.frames[t["frame"]] = (vision, px.clone(), grid.clone())
            if text is None:
                text = self.texts[(t["ts"], t["after"])] = (head, tail)
        return text[0] + frame[0] + text[1], frame[1], frame[2]

    def reply(self, text):
        r = self.replies.get(text)
        if r is None:
            if len(self.replies) > 20000:
                self.replies.clear()
            r = self.replies[text] = self.tok.encode(text) + [self.ids["im_end"], self.ids["nl"]]
        return r

    def window(self, turns, pixels=True):
        """ids (ending with '<|im_start|>assistant\\n' of the last turn when it has no reply), pixel rows, grids."""
        ids, px, grids = [], [], []
        for t in turns:
            seg, p, g = self.segment(t)
            ids.extend(seg)
            if pixels:
                px.append(p); grids.append(g)
            if t["assistant"] is not None:
                ids.extend(self.reply(t["assistant"]))
        return ids, px, grids

    def release_frames(self):
        self.frames.clear()


class StreamRules:
    """Step 0: a sensing token (the forced one for the always-HIGH control). Step 1: the space. Then free."""

    def __init__(self, prompt_len, ids, forced):
        self.prompt_len, self.ids, self.forced = prompt_len, ids, forced

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_len
        if step > 1:
            return scores
        new = torch.full_like(scores, float("-inf"))
        if step == 0:
            keep = [self.ids[SENSE_HI], self.ids[SENSE_LO]] if self.forced is None else [self.ids[self.forced]]
            new[:, keep] = scores[:, keep]
        else:
            new[:, [self.ids["space"]]] = 0.0
        return new


class EvalStreamODA(FrameworkEvalClass):
    MODEL_FREE = False      # the CPU preflight sets this to build the object without weights

    def _model_init(self):
        adapter._install_streamoadaptive2_globals()
        adapter._patch_base_functions()
        if adapter.system_prompt():
            raise RuntimeError("OVO_STREAMO_SYSTEM_PROMPT must be empty: the StreamODA Qwen3.5 models were trained without one")
        panel = load_eval_panel()
        model_dir, weights = os.environ["STREAMODA_MODEL_DIR"], os.environ["STREAMODA_WEIGHTS"]
        load = not self.MODEL_FREE
        model, processor, tok, template, pre, ids, info = panel.build_tools(model_dir, load, weights if load else None, "cuda:0")
        ids = dict(ids)
        ids[START] = tok.convert_tokens_to_ids(START)
        for name in (SENSE_HI, SENSE_LO, SILENCE, START):
            assert tok.encode(name) == [ids[name]], f"{name} is not one token"
        self.model, self.processor, self.tok, self.template, self.pre, self.ids, self.load_info = \
            model, processor, tok, template, pre, ids, info
        self.enc = TrainerEncoder(tok, template, ids)
        self.stop_ids = sorted({ids["im_end"], ids["im_start"], ids[SILENCE], tok.convert_tokens_to_ids("<|endoftext|>"),
                                *( [tok.eos_token_id] if tok.eos_token_id is not None else [] )})
        self.calls = self.selfchecks = 0
        self.kinds = {"silence": 0, "answer": 0, "text_without_start": 0, "empty": 0, "hit_max_new_tokens": 0}
        self.selfcheck_every = int(os.environ.get("STREAMODA_SELFCHECK_EVERY", "50"))
        if load:
            self._verify_weights(weights)
        print("[streamoda] setup " + json.dumps({k: v for k, v in info.items() if k not in ("missing_keys", "unexpected_keys")}), flush=True)

    def _verify_weights(self, weights):
        """Every tensor of the live model that the file holds must equal the file (after the visual-key rename)."""
        from safetensors import safe_open
        state = self.model.state_dict()
        covered, differ, absent = set(), [], []
        with safe_open(weights, framework="pt") as f:
            for key in f.keys():
                k = key
                if k not in state and k.startswith("model.language_model.visual."):
                    k = "model.visual." + k[len("model.language_model.visual."):]
                if k not in state:
                    absent.append(key); continue
                want = f.get_tensor(key)
                have = state[k]
                if want.shape == have.shape and torch.equal(want.to(device=have.device, dtype=have.dtype), have):
                    covered.add(k)
                else:
                    differ.append(key)
        tied = self.model.get_output_embeddings().weight is self.model.get_input_embeddings().weight
        uncovered = [k for k in state if k not in covered and not (k == "lm_head.weight" and tied)]
        if differ or absent or uncovered:
            raise RuntimeError(f"[streamoda] LOADED WEIGHTS DO NOT MATCH {weights}: identical {len(covered)}, different "
                               f"{len(differ)} (first {differ[:3]}), file tensors not in the model {absent[:3]}, "
                               f"model tensors without an identical file tensor {uncovered[:3]}, head tied {tied}")
        print(f"[streamoda] weights verified: {len(covered)} tensors of the live model identical to {weights}; "
              f"output head tied to the word embeddings: {tied}", flush=True)

    # ---- encoding -------------------------------------------------------------------------------------------
    def _processor_inputs(self, prompt, messages):
        raise RuntimeError("the base evaluator's processor path is not used for the StreamODA Qwen3.5 models")

    def _render_generation_prompt(self, messages):
        return ""

    def _window_tokens(self, messages):
        turns = split_messages(messages)
        ids, _, _ = self.enc.window(turns, pixels=False)
        return len(ids)

    def _fits_token_budget(self, messages):
        max_tokens = self._max_eval_tokens()
        return max_tokens <= 0 or self._window_tokens(messages) <= max_tokens

    def _stream_rules(self, prompt_len, forced_sense, forced_tag):
        if forced_tag is not None:
            raise NotImplementedError("OVO-Bench does not force discourse tags")
        return StreamRules(prompt_len, self.ids, forced_sense)

    # ---- decoding -------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def _generate_turn(self, messages, forced_sense=None, forced_tag=None, include_sense=True):
        if not include_sense:
            raise NotImplementedError("each turn must include a sensing token")
        if forced_sense not in (None, "hi", "low"):
            raise ValueError(forced_sense)
        turns = split_messages(messages)
        if not turns or turns[-1]["assistant"] is not None or any(t["assistant"] is None for t in turns[:-1]):
            raise RuntimeError("the window must end with one unanswered user turn")
        ids, px, grids = self.enc.window(turns)
        self.calls += 1
        if self.selfcheck_every and (self.calls == 1 or self.calls % self.selfcheck_every == 0):
            ref_ids, ref_px, ref_grid = self.enc.full(turns)
            cut = len(ref_ids) - len(self.enc.dummy)
            if ref_ids[:cut] != ids or not torch.equal(ref_px, torch.cat(px)) or not torch.equal(ref_grid, torch.stack(grids)):
                raise RuntimeError("[streamoda] SELF-CHECK FAILED: the cached window differs from the trainer's encoding")
            self.selfchecks += 1
        max_new = int(getattr(self.args, "max_new_tokens", 64))
        if len(ids) + max_new + 2 > 22000:
            raise RuntimeError(f"window of {len(ids)} tokens leaves no room under the trained length of 22,000")
        self._audit_input_tokens = len(ids)
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([ids], device=device)
        mm = torch.tensor([self.template._create_mm_token_type_ids(self.template.processor, ids)], device=device)
        forced_name = None if forced_sense is None else (SENSE_HI if forced_sense == "hi" else SENSE_LO)
        # Frame-rate controls: STREAMODA_RATE_ONLY=1 keeps the base evaluator's
        # OVO_STREAMO_FORCE_SENSE for the frame rate (the evaluator's sampling) but lets the model write its own
        # sensing token. Forcing the token itself silences this model: its answers come with <|sense_lo|>.
        if os.environ.get("STREAMODA_RATE_ONLY", "0") == "1":
            forced_name = None
        out = self.model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=mm,
            pixel_values=torch.cat(px).to(device=device, dtype=self.model.dtype),
            image_grid_thw=torch.stack(grids).to(device),
            do_sample=False, num_beams=1, max_new_tokens=max_new, eos_token_id=self.stop_ids,
            pad_token_id=self.tok.pad_token_id, logits_processor=[self._stream_rules(len(ids), forced_name, forced_tag)],
            output_logits=True, return_dict_in_generate=True)
        gen = out.sequences[0, len(ids):].tolist()
        raw0 = out.logits[0][0].float()
        hi, lo = raw0[self.ids[SENSE_HI]].item(), raw0[self.ids[SENSE_LO]].item()
        p_hi = float(torch.softmax(torch.tensor([hi, lo]), 0)[0])
        sense = SENSE_HI if gen[0] == self.ids[SENSE_HI] else SENSE_LO
        assert gen[0] in (self.ids[SENSE_HI], self.ids[SENSE_LO]) and gen[1] == self.ids["space"], gen[:3]
        rest = gen[2:]
        stopped = bool(rest) and rest[-1] in self.stop_ids
        if rest and rest[0] == self.ids[SILENCE]:
            kind, text = "silence", ""
        else:
            body = []
            for token in rest:
                if token in self.stop_ids:
                    break
                body.append(token)
            if body and body[0] == self.ids[START]:
                kind, text = "answer", self.tok.decode(body[1:]).strip()
            else:
                kind, text = "text_without_start", self.tok.decode(body).strip()
            if not text:
                kind = "empty"
        if not stopped:
            self.kinds["hit_max_new_tokens"] += 1
        self.kinds[kind] += 1
        if kind == "answer":
            generated = f"{sense} {START} {text}"
        elif kind == "text_without_start":
            generated = f"{sense} {text}"
        else:
            generated = f"{sense} {SILENCE}"
        self._last_decode_debug = {
            "sense_candidates": {SENSE_HI: {"logit": hi, "prob_two_way": p_hi}, SENSE_LO: {"logit": lo, "prob_two_way": 1.0 - p_hi}},
            "free_top_is_sense": int(raw0.argmax()) in (self.ids[SENSE_HI], self.ids[SENSE_LO]),
            "forced_sense": forced_sense, "kind": kind, "new_tokens": len(gen), "stopped": stopped,
            "input_tokens": len(ids), "frames": len(turns)}
        return generated

    def _generate_turn_cached(self, *args, **kwargs):
        raise RuntimeError("the KV-cache mode is not used")
