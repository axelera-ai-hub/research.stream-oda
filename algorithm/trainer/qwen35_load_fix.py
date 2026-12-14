"""Loading fix for Qwen3.5 vision-language checkpoints under transformers 5.5.4 + DeepSpeed ZeRO-3.

What goes wrong without it: transformers keeps a key-renaming rule for the TEXT-ONLY Qwen3.5 model
("qwen3_5_text": ^model.language_model. -> model.), collected from the language-model sub-module of
the vision-language model. The normal loader applies it safely. The DeepSpeed ZeRO-3 loader
(modeling_utils.py: "if is_deepspeed_zero3_enabled()", integrations/deepspeed.py:
_apply_weight_conversions_to_state_dict) applies it to every checkpoint name and silently drops the
names that no longer match: every model.language_model.* tensor. The language model, the word
embeddings and the output head then stay randomly initialised ("MISSING: newly initialized" in the
load report) and training starts from a random language model. On save the same rule, reversed,
writes the vision tower as model.language_model.visual.*.

What this file does when imported (for the trainer: add it to --custom_register_path):
  1. removes that rule for this process, so checkpoint names are used as they are, on load and save
     (checkpoints are then saved with the vision tower as model.visual.*);
  2. wraps Qwen3_5ForConditionalGeneration.from_pretrained so that every load from a local folder
     (a) fails if the loader reports any missing tensor, and (b) is compared, tensor by tensor, with
     the safetensors files in that folder (under ZeRO-3 each tensor is gathered from all ranks
     first); any tensor that differs or was not loaded stops the program.
Nothing in the shared environment or in the trainer code is modified.
"""
import glob
import os

import torch

TAG = '[loadfix]'
EMBEDDING = 'model.language_model.embed_tokens.weight'
HEAD = 'lm_head.weight'
ORIGINAL_RULE = None


def remove_text_rule():
    global ORIGINAL_RULE
    from transformers import conversion_mapping as cm
    rule = cm.get_checkpoint_conversion_mapping('qwen3_5_text')
    if ORIGINAL_RULE is None:
        ORIGINAL_RULE = rule
    cm.register_checkpoint_conversion_mapping('qwen3_5_text', [], overwrite=True)
    print(f'{TAG} key-renaming rule qwen3_5_text removed for this process ({len(rule or [])} rule(s) before)', flush=True)


def zero3_enabled():
    try:
        from transformers.integrations import is_deepspeed_zero3_enabled
        return bool(is_deepspeed_zero3_enabled())
    except Exception:
        return False


def compare_with_files(model, model_dir):
    """Tensors identical to / different from / absent from the safetensors files in model_dir.

    Under ZeRO-3 a parameter is split over the ranks, so each one is gathered first. Every rank walks
    the files in the same order, which keeps the gathers of all ranks in step."""
    from safetensors import safe_open
    files = sorted(glob.glob(os.path.join(str(model_dir), '*.safetensors')))
    zero3 = zero3_enabled()
    params = dict(model.named_parameters())
    state = model.state_dict()

    def current(key):
        if zero3 and key in params:
            import deepspeed
            with deepspeed.zero.GatheredParameters([params[key]], modifier_rank=None):
                return params[key].data.detach().cpu().clone()
        return state[key].detach().cpu()

    same, differ, unused = [], [], []
    for path in files:
        with safe_open(path, framework='pt') as handle:
            for key in sorted(handle.keys()):
                if key not in state:
                    unused.append(key)
                    continue
                want, have = handle.get_tensor(key), current(key)
                if want.shape == have.shape and torch.equal(want.to(have.dtype), have):
                    same.append(key)
                else:
                    differ.append(key)
    loaded = set(same) | set(differ)
    not_in_files = [key for key in state if key not in loaded]
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    return dict(files=files, same=same, differ=differ, unused=unused, not_in_files=not_in_files, head_tied=tied,
                zero3=zero3)


def verify_against_files(model, model_dir):
    r = compare_with_files(model, model_dir)
    if not r['files']:
        raise RuntimeError(f'{TAG} no safetensors files in {model_dir}: cannot verify the loaded weights')
    not_loaded = [k for k in r['not_in_files'] if not (k == HEAD and r['head_tied'])]
    unused = [k for k in r['unused'] if not k.startswith('mtp.')]   # mtp.* is not part of this model class
    if r['differ'] or not_loaded or unused:
        raise RuntimeError(
            f'{TAG} LOADED WEIGHTS DO NOT MATCH {model_dir}: {len(r["differ"])} tensors differ from the files '
            f'(first: {r["differ"][:3]}), {len(not_loaded)} model tensors have no file tensor (first: {not_loaded[:3]}), '
            f'{len(unused)} file tensors were not used (first: {unused[:3]}). Refusing to continue.')
    print(f'{TAG} verified: {len(r["same"])} tensors identical to the files in {model_dir}; output head tied to the '
          f'word embeddings: {r["head_tied"]}; file tensors outside this model class (mtp.*): {len(r["unused"])}; '
          f'DeepSpeed ZeRO-3 loader: {r["zero3"]}', flush=True)
    return r


def install_guard():
    from transformers import Qwen3_5ForConditionalGeneration as cls
    if getattr(cls, '_loadfix_guard', False):
        return
    original = cls.from_pretrained.__func__

    def from_pretrained(klass, pretrained_model_name_or_path, *args, **kwargs):
        wanted_info = kwargs.pop('output_loading_info', False)
        model, info = original(klass, pretrained_model_name_or_path, *args, output_loading_info=True, **kwargs)
        tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
        missing = sorted(k for k in info.get('missing_keys', ()) if not (k == HEAD and tied))
        if missing or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError(
                f'{TAG} THE LOADER LEFT TENSORS UNLOADED from {pretrained_model_name_or_path}: {len(missing)} missing '
                f'(first: {missing[:3]}), mismatched {len(info.get("mismatched_keys", ()))}, errors '
                f'{list(info.get("error_msgs", ()))[:2]}. Refusing to continue.')
        if os.environ.get('QWEN35_LOADFIX_VERIFY', '1') == '0':
            print(f'{TAG} value check switched off by QWEN35_LOADFIX_VERIFY=0 (no tensor reported missing)', flush=True)
        elif os.path.isdir(str(pretrained_model_name_or_path)):
            verify_against_files(model, pretrained_model_name_or_path)
        else:
            raise RuntimeError(f'{TAG} {pretrained_model_name_or_path} is not a local folder: cannot verify the loaded weights')
        return (model, info) if wanted_info else model

    cls.from_pretrained = classmethod(from_pretrained)
    cls._loadfix_guard = True
    print(f'{TAG} load verification installed on Qwen3_5ForConditionalGeneration.from_pretrained', flush=True)


remove_text_rule()
install_guard()
