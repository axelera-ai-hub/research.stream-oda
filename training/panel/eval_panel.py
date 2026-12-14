#!/usr/bin/env python3
"""Held-out panel evaluation for the StreamODA Qwen3.5 runs.

Streams each panel clip to the model one frame at a time, the way the labels describe it:
  user turn      <T.N seconds><|vision_start|><|video_pad|><|vision_end|>[\nquestion]
  assistant turn <|sense_hi|>|<|sense_lo|> + " " + <|silence|> | <|start|> text
A second has 1 frame (.0) or 3 frames (.0/.3/.7); the sensing token on the last frame of
second T sets the rate of T+1.  The stream starts LOW, never stops at an answer, and the
history is the model's own output.

Every user turn is encoded by the trainer's own preprocessor + template (train mode), so
token ids and pixel values are the ones the training run sees.  Read-only on videos and
weights; writes only under --out.
"""
import argparse, hashlib, json, math, os, re, sys, time

import torch

MAX_PREFIX = 22000        # the trainer's --max_length
MAX_NEW = 48
CHUNK_SECONDS = 50        # 150 frames per encoding call (trainer limit: 256 visual requests)


def build_tools(model_dir, load_model, weights=None, device="cuda:0"):
    from swift.llm import get_model_tokenizer, get_template
    from adaptive_qwen_preprocessor import AdaptiveQwenTimestampPreprocessor
    import sensing_loss as a
    new_tokens = list(a.base.SENSE_TOKEN_STRINGS + a.base.TAG_TOKEN_STRINGS)
    kw = dict(model_type="qwen3_5_vl", use_hf=True, new_special_tokens=new_tokens)
    info = {}
    if load_model:
        model, processor = get_model_tokenizer(model_dir, torch_dtype=torch.bfloat16, device_map=device,
                                               attn_impl="sdpa", **kw)
        emb = model.get_input_embeddings().weight
        info["embedding_rows"] = int(emb.shape[0])
        info["config_vocab_size"] = int(model.config.vocab_size) if hasattr(model.config, "vocab_size") else \
            int(model.config.text_config.vocab_size)
        if weights:
            from safetensors.torch import load_file
            sd = load_file(weights)
            # transformers 5.5.4 saves this model's vision tower as model.language_model.visual.* (its
            # save-time key conversion); in the module it is model.visual.*
            cur = model.state_dict()
            src, dst = "model.language_model.visual.", "model.visual."
            renamed = 0
            for k in [k for k in sd if k.startswith(src) and k not in cur]:
                k2 = dst + k[len(src):]
                if k2 in cur and k2 not in sd:
                    sd[k2] = sd.pop(k); renamed += 1
            info["renamed_visual_keys"] = renamed
            # sanity: the vision tower and aligner are frozen in training, the language model is not
            common = [k for k in sd if k in cur and sd[k].shape == cur[k].shape]
            diff = [k for k in common if not torch.equal(sd[k].to(cur[k].dtype), cur[k].cpu())]
            vis = [k for k in common if k.startswith(dst)]
            info["visual_tensors"] = len(vis)
            info["visual_tensors_differing_from_base"] = sum(1 for k in diff if k.startswith(dst))
            info["other_tensors"] = len(common) - len(vis)
            info["other_tensors_differing_from_base"] = sum(1 for k in diff if not k.startswith(dst))
            print("WEIGHTS", json.dumps({k: info[k] for k in ("renamed_visual_keys", "visual_tensors",
                  "visual_tensors_differing_from_base", "other_tensors", "other_tensors_differing_from_base")}), flush=True)
            del cur
            res = model.load_state_dict(sd, strict=False)
            missing = [k for k in res.missing_keys if k != "lm_head.weight"]
            info["weights"] = weights
            info["weights_tensors"] = len(sd)
            info["missing_keys"] = missing
            info["unexpected_keys"] = list(res.unexpected_keys)
            if missing or res.unexpected_keys:
                raise SystemExit(f"checkpoint does not match the model: missing={missing[:5]} "
                                 f"unexpected={list(res.unexpected_keys)[:5]}")
            del sd
        model.eval()
    else:
        model = None
        _, processor = get_model_tokenizer(model_dir, load_model=False, **kw)
    tok = processor.tokenizer
    info["tokenizer_len"] = len(tok)
    template = get_template("qwen3_5_vl", processor, default_system="", max_length=10 ** 9,
                            padding_free=False, truncation_strategy="raise")
    template.set_mode("train")
    pre = AdaptiveQwenTimestampPreprocessor(
        fps=3.0, frame_output_dir=os.environ["STREAMING_VIDEO_FRAME_DIR"], compact_video=True,
        lazy_frames=True, enable_memory_cache=False, frame_tolerance=0, num_workers=2,
        media_mode="image_frames")
    ids = {name: tok.convert_tokens_to_ids(name) for name in
           ["<|sense_hi|>", "<|sense_lo|>", "<|silence|>", "<|start|>", "<|im_start|>", "<|im_end|>"]}
    probe = tok.encode("<|sense_hi|> <|silence|>")
    assert probe[0] == ids["<|sense_hi|>"] and probe[2] == ids["<|silence|>"] and len(probe) == 3, probe
    ids["space"] = probe[1]
    ids["im_start"], ids["im_end"] = ids["<|im_start|>"], ids["<|im_end|>"]
    ids["nl"] = tok.encode("\n")
    assert len(ids["nl"]) == 1
    ids["nl"] = ids["nl"][0]
    info["token_ids"] = dict(ids)
    return model, processor, tok, template, pre, ids, info


class Encoder:
    """Turns user contents into (token ids, pixel rows) segments through the trainer path."""

    def __init__(self, tok, template, pre, ids):
        self.tok, self.template, self.pre, self.ids = tok, template, pre, ids
        self.tail = tok.encode("<|im_start|>assistant\n")

    def segments(self, video_path, contents):
        out = []
        for i in range(0, len(contents), CHUNK_SECONDS * 3):
            out.extend(self._chunk(video_path, contents[i:i + CHUNK_SECONDS * 3]))
        return out

    def _chunk(self, video_path, contents):
        messages = []
        for c in contents:
            messages.append({"role": "user", "content": c})
            messages.append({"role": "assistant", "content": "<|sense_hi|> <|silence|>"})
        row = {"dataset_format": "streamoadaptive2_qwen3_native_video_timestamp", "messages": messages,
               "videos": [video_path], "video_name": os.path.basename(video_path), "task_type": "QA",
               "source": "eval_panel", "sample_id": "eval_panel", "messages_use_local_timestamps": False,
               "stream_timestamp_offset_second": 0.0}
        pr = self.pre.preprocess(row)
        if pr is None:
            raise RuntimeError(f"trainer preprocessor rejected the clip {video_path}")
        enc = self.template.encode(pr)
        ids, px, grid = list(enc["input_ids"]), enc["pixel_values"], enc["image_grid_thw"]
        assert len(grid) == len(contents), (len(grid), len(contents))
        starts = [i for i, t in enumerate(ids) if t == self.ids["im_start"]]
        assert len(starts) == 2 * len(contents), (len(starts), len(contents))
        dummy = [self.ids["<|sense_hi|>"], self.ids["space"], self.ids["<|silence|>"], self.ids["im_end"]]
        segs, row0 = [], 0
        for k in range(len(contents)):
            u0, a0 = starts[2 * k], starts[2 * k + 1]
            seg = ids[u0:a0 + len(self.tail)]
            assert seg[-len(self.tail):] == self.tail
            assert ids[a0 + len(self.tail):a0 + len(self.tail) + 4] == dummy
            n = int(grid[k][0] * grid[k][1] * grid[k][2])
            segs.append({"ids": seg, "px": px[row0:row0 + n].clone(), "grid": grid[k].clone()})
            row0 += n
        assert row0 == px.shape[0]
        return segs


def user_content(ts, question=None):
    c = f"<{ts:.1f} seconds><|vision_start|><|video_pad|><|vision_end|>"
    return c + (f"\n{question}" if question else "")


class StreamRules(torch.nn.Module):
    """Step 0: sensing token only.  Step 1: the space.  Afterwards free."""

    def __init__(self, prompt_len, ids):
        super().__init__()
        self.prompt_len, self.ids = prompt_len, ids

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_len
        if step > 1:
            return scores
        new = torch.full_like(scores, float("-inf"))
        keep = [self.ids["<|sense_hi|>"], self.ids["<|sense_lo|>"]] if step == 0 else [self.ids["space"]]
        new[:, keep] = scores[:, keep] if step == 0 else 0.0
        return new


@torch.inference_mode()
def run_item(item, model, tok, template, enc, ids, device):
    t0, t1 = int(item["stream"][0]), int(item["stream"][1])
    qsec = int(math.floor(item["question_time"]))
    contents, index = [], {}
    for T in range(t0, t1):
        for d in (0.0, 0.3, 0.7):
            ts = round(T + d, 1)
            index[ts] = len(contents)
            contents.append(user_content(ts, item["question"] if (T == qsec and d == 0.0) else None))
    segs = enc.segments(item["source_path"], contents)
    prefix, px, grids, turns = [], [], [], []
    rate_high, stopped = False, None
    for T in range(t0, t1):
        frames = (0.0, 0.3, 0.7) if rate_high else (0.0,)
        for d in frames:
            ts = round(T + d, 1)
            seg = segs[index[ts]]
            if len(prefix) + len(seg["ids"]) + MAX_NEW + 2 > MAX_PREFIX:
                stopped = {"second": T, "ts": ts, "prefix_tokens": len(prefix)}
                break
            prefix.extend(seg["ids"]); px.append(seg["px"]); grids.append(seg["grid"])
            input_ids = torch.tensor([prefix], device=device)
            mm = torch.tensor([template._create_mm_token_type_ids(template.processor, prefix)], device=device)
            out = model.generate(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids), mm_token_type_ids=mm,
                pixel_values=torch.cat(px).to(device=device, dtype=model.dtype),
                image_grid_thw=torch.stack(grids).to(device),
                do_sample=False, num_beams=1, max_new_tokens=MAX_NEW, eos_token_id=ids["im_end"],
                pad_token_id=tok.pad_token_id, logits_processor=[StreamRules(len(prefix), ids)],
                output_logits=True, return_dict_in_generate=True)
            gen = out.sequences[0, len(prefix):].tolist()
            torch.cuda.empty_cache()   # keep the reserved GPU memory close to what is in use
            raw0 = out.logits[0][0].float()
            hi, lo = raw0[ids["<|sense_hi|>"]].item(), raw0[ids["<|sense_lo|>"]].item()
            free_top = int(raw0.argmax())
            ended = bool(gen) and gen[-1] == ids["im_end"]
            body = gen[:-1] if ended else gen
            sense = "hi" if body[0] == ids["<|sense_hi|>"] else "lo"
            rest = body[2:]
            if rest == [ids["<|silence|>"]]:
                kind = "silence"
            elif rest and rest[0] == ids["<|start|>"]:
                kind = "answer"
            else:
                kind = "other"
            text = tok.decode(rest[1:] if kind == "answer" else rest).strip() if kind != "silence" else ""
            turns.append({"ts": ts, "second": T, "sense": sense, "hi_minus_lo": round(hi - lo, 4),
                          "free_top_is_sense": free_top in (ids["<|sense_hi|>"], ids["<|sense_lo|>"]),
                          "free_top": tok.convert_ids_to_tokens(free_top), "kind": kind, "text": text,
                          "closed": ended, "prefix_tokens": len(prefix)})
            prefix.extend(body + [ids["im_end"], ids["nl"]])
        if stopped:
            break
        rate_high = turns[-1]["sense"] == "hi"
    return {"id": item["id"], "source": item["source"], "stream": [t0, t1], "question_time": item["question_time"],
            "span": item["span"], "question": item["question"], "reference": item.get("reference"),
            "event": item.get("event"), "turns": turns, "stopped_at_context_limit": stopped,
            "final_prefix_tokens": len(prefix)}


def validate(args, tok, template, pre, enc, ids):
    """Rebuild real label rows from per-turn segments and compare with the trainer's encoding."""
    wanted = {int(x) for x in args.validate_lines.split(",")}
    rows = {}
    with open(args.labels) as f:
        for n, line in enumerate(f, 1):
            if n in wanted:
                rows[n] = json.loads(line)
                if len(rows) == len(wanted):
                    break
    ok = True
    for n, row in sorted(rows.items()):
        ref = template.encode(pre.preprocess(row))
        users = [m["content"] for m in row["messages"] if m["role"] == "user"]
        assts = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        segs = enc.segments(row["videos"][0], users)
        mine, px = [], []
        for seg, a in zip(segs, assts):
            mine.extend(seg["ids"] + tok.encode(a) + [ids["im_end"], ids["nl"]]); px.append(seg["px"])
        mine = mine[:-1]
        same_ids = mine == list(ref["input_ids"])
        same_px = torch.equal(torch.cat(px), ref["pixel_values"])
        same_grid = torch.equal(torch.stack([s["grid"] for s in segs]), ref["image_grid_thw"])
        print(f"validate line {n}: turns={len(users)} tokens={len(mine)} ids_equal={same_ids} "
              f"pixels_equal={same_px} grid_equal={same_grid}", flush=True)
        ok = ok and same_ids and same_px and same_grid
    print("VALIDATION", "PASSED" if ok else "FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model folder (tokenizer, processor, config)")
    ap.add_argument("--weights", help="model.safetensors of a checkpoint; default: the base model's weights")
    ap.add_argument("--panel")
    ap.add_argument("--out")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--label", default="")
    ap.add_argument("--labels", help="label file for --validate-lines")
    ap.add_argument("--validate-lines", default="")
    ap.add_argument("--limit-seconds", type=int, default=0, help="debug: cut each stream")
    args = ap.parse_args()
    device = "cuda:0"
    load_model = bool(args.panel)
    if load_model and os.environ.get("EVAL_MEM_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["EVAL_MEM_FRACTION"]), 0)
    model, processor, tok, template, pre, ids, info = build_tools(args.model, load_model, args.weights, device)
    enc = Encoder(tok, template, pre, ids)
    print("setup", json.dumps(info), flush=True)
    if args.validate_lines:
        if not validate(args, tok, template, pre, enc, ids):
            raise SystemExit(2)
    if not args.panel:
        return
    si, sn = (int(x) for x in args.shard.split("/"))
    items = [json.loads(l) for l in open(args.panel)]
    panel_sha = hashlib.sha256(open(args.panel, "rb").read()).hexdigest()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"traces.shard{si}of{sn}.jsonl")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    t_start = time.time()
    with open(path + ".partial", "w") as f:
        f.write(json.dumps({"meta": {"label": args.label, "model": args.model, "weights": args.weights,
                                     "panel": args.panel, "panel_sha256": panel_sha, "shard": args.shard,
                                     "setup": info, "max_prefix": MAX_PREFIX, "max_new": MAX_NEW}}) + "\n")
        for n, item in enumerate(items):
            if n % sn != si:
                continue
            if args.limit_seconds:
                item = dict(item, stream=[item["stream"][0],
                                          min(item["stream"][1], item["stream"][0] + args.limit_seconds)])
            t = time.time()
            res = run_item(item, model, tok, template, enc, ids, device)
            res["seconds_taken"] = round(time.time() - t, 1)
            f.write(json.dumps(res) + "\n"); f.flush()
            hi = sum(1 for x in res["turns"] if x["sense"] == "hi")
            print(f"item {n} {item['id']} frames={len(res['turns'])} hi_tokens={hi} "
                  f"answers={sum(1 for x in res['turns'] if x['kind'] == 'answer')} "
                  f"other={sum(1 for x in res['turns'] if x['kind'] == 'other')} {res['seconds_taken']}s", flush=True)
    os.replace(path + ".partial", path)
    print(f"DONE shard {args.shard} in {time.time() - t_start:.0f}s peak_gpu_mem_gib="
          f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f}", flush=True)


if __name__ == "__main__":
    main()
