"""Apply sensing supervision while retaining the base objective for other tokens.

Final-only zeros nonfinal sensing contributions without changing the original
valid-token denominator or microbatch class-balancing coefficients. It retains
all teacher-forced input tokens. The terminal interval's last emission is kept.
This is an explicit convention, not a claim that its next interval is observed.
"""
import math
import os
import re
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import base_loss as base

TIMESTAMP = re.compile(r'<\s*(\d+(?:\.\d+)?)\s+seconds\s*>')
SENSE = re.compile(r'<\|sense_(?:hi|lo)\|>')


def final_action_plan(messages):
    """Return (sense string, final-in-represented-second) in assistant order."""
    events, pending = [], None
    previous = -float('inf')
    for message in messages:
        if message['role'] == 'user':
            times = TIMESTAMP.findall(message['content'])
            if len(times) != 1:
                raise ValueError('Each user turn must have exactly one timestamp')
            pending = float(times[0])
        elif message['role'] == 'assistant':
            tokens = SENSE.findall(message['content'])
            if len(tokens) != 1 or pending is None:
                raise ValueError('Expected one sensing token paired with a timestamp')
            if pending <= previous:
                raise ValueError('Timestamps must strictly increase')
            events.append((tokens[0], math.floor(pending + 1e-6)))
            previous, pending = pending, None
    if not events:
        raise ValueError('No timestamp/sensing pairs')
    return [(token, i == len(events) - 1 or sec != events[i + 1][1])
            for i, (token, sec) in enumerate(events)]


SPEECH = re.compile(r'<\|(?:start|append|carry)\|>')


def silence_before_answer_plan(messages):
    """Per assistant turn: True for a silence that is in the same second as, and before, an answer."""
    turns, pending = [], None
    for message in messages:
        if message['role'] == 'user':
            pending = float(TIMESTAMP.findall(message['content'])[0])
        elif message['role'] == 'assistant':
            content = message['content']
            kind = 'speech' if SPEECH.search(content) else ('silence' if '<|silence|>' in content else 'other')
            turns.append((math.floor(pending + 1e-6), kind))
    plan, answer_second = [False] * len(turns), None
    for k in range(len(turns) - 1, -1, -1):
        second, kind = turns[k]
        if kind == 'speech':
            answer_second = second
        elif kind == 'silence' and answer_second == second:
            plan[k] = True
    return plan


def align_ignore_mask(labels, plan, token_map):
    tag_ids = {token_map[t] for t in base.TAG_TOKEN_STRINGS}
    positions = [i for i, label in enumerate(labels) if label in tag_ids]
    if len(positions) != len(plan):
        raise ValueError('Discourse labels lost or duplicated during encoding/truncation')
    mask = [False] * len(labels)
    for pos, ignore in zip(positions, plan):
        if ignore:
            if labels[pos] != token_map['<|silence|>']:
                raise ValueError('Ignore plan selects a label that is not a silence tag')
            mask[pos] = True
    return mask


def checked_token_map(tokenizer):
    result = {}
    for token in base.SENSE_TOKEN_STRINGS + base.TAG_TOKEN_STRINGS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == getattr(tokenizer, 'unk_token_id', None):
            raise ValueError(f'Control token is not registered as one token: {token}')
        result[token] = ids[0]
    if len(set(result.values())) != 6:
        raise ValueError('Control token IDs must be distinct')
    return result


def align_final_mask(labels, plan, token_map):
    sense_ids = {token_map[t] for t in base.SENSE_TOKEN_STRINGS}
    positions = [i for i, label in enumerate(labels) if label in sense_ids]
    if len(positions) != len(plan):
        raise ValueError('Sensing labels lost or duplicated during encoding/truncation')
    mask = [False] * len(labels)
    for pos, (token, final) in zip(positions, plan):
        if labels[pos] != token_map[token]:
            raise ValueError('Sensing label order changed during encoding')
        mask[pos] = final
    return mask


def streamoda_loss(outputs, labels, num_items_in_batch=None, trainer=None, final_mask=None, **kwargs):
    unsupported = ('STREAMO_LAMBDA_TEXT', 'STREAMO_LAMBDA_TAG', 'STREAMO_LAMBDA_SPEECH',
                   'STREAMO_LAMBDA_START', 'STREAMO_LAMBDA_MARGIN',
                   'STREAMO_TAG_TOKEN_MULTIPLIERS', 'STREAMO_SENSE_TOKEN_MULTIPLIERS')
    for name in unsupported:
        if name in os.environ:
            raise ValueError(f'{name} is not supported by the sensing objective; refusing a silent no-op')
    mode = os.environ.get('STREAMO_SENSING_SUPERVISION', 'dense')
    if mode not in {'dense', 'final'}:
        raise ValueError(f'Unknown sensing supervision: {mode}')
    multiplier = float(os.environ.get('STREAMO_LAMBDA_SENSE', '1'))
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError('Sensing multiplier must be finite and nonnegative')
    checked_token_map(base._get_tokenizer_from_trainer(trainer))
    if not (labels[..., 1:] != -100).any():
        return outputs.logits.sum() * 0
    original = base.stream_aura_tag_loss(outputs, labels, num_items_in_batch, trainer)
    if mode == 'dense' and multiplier == 1:
        return original
    targets = labels[..., 1:].to(outputs.logits.device)
    valid = targets != -100
    token_maps = base._resolve_stream_token_maps(trainer)
    sense = base._token_membership_mask(targets, token_maps['sense'].values()) & valid
    if not sense.any():
        return original
    targets_sense = targets[sense]
    ce = F.cross_entropy(outputs.logits[..., :-1, :][sense].float(), targets_sense, reduction='none')
    focal = base._focal_group_weights(torch.exp(-ce), targets_sense,
                                     torch.ones_like(targets_sense, dtype=torch.bool),
                                     gamma=float(os.environ.get('STREAMO_GAMMA_SENSE', '2')),
                                     auto_alpha=True)
    if mode == 'final':
        if final_mask is None:
            final_mask = getattr(trainer, '_stream_final_sense_mask', None)
        if final_mask is None or final_mask.shape != labels.shape:
            raise ValueError('Final-only sensing requires an aligned final-action mask')
        final_mask = final_mask.to(targets.device)
        if (final_mask[..., 1:] & ~sense).any():
            raise ValueError('Final-action mask selects a non-sensing or ignored label')
        keep = final_mask[..., 1:][sense].float()
    else:
        keep = torch.ones_like(ce)
    base._update_custom_metric(trainer, 'sense_supervised_fraction', keep.mean())
    return original + ((multiplier * keep - 1) * focal * ce).sum() / valid.sum()


def install_swift_hooks():
    """Process-local adapters; shared Swift installation is never edited."""
    from swift.llm.template.base import Template
    from swift.trainers.trainers import Seq2SeqTrainer
    from swift.plugin.loss import loss_mapping
    from metadata_length import install_image_hooks, metadata_length_context
    install_image_hooks()
    if os.environ.get('STREAMO_DISABLE_CUDNN_SDPA', '1') == '1':
        torch.backends.cuda.enable_cudnn_sdp(False)
    loss_mapping['streamoda_loss'] = streamoda_loss
    if getattr(Template, '_streamoda_loss_hooks', False):
        return
    original_encode = Template._encode_truncated
    original_collate = Template.data_collator
    original_compute = Seq2SeqTrainer.compute_loss

    def encode(self, inputs):
        if self.mode != 'train':
            return original_encode(self, inputs)
        if self.packing or self.padding_free or self.truncation_strategy != 'raise':
            raise ValueError('Sensing supervision requires no packing, padding_free=false, truncation_strategy=raise')
        plan = final_action_plan(inputs.messages)
        mapping = checked_token_map(self.tokenizer)
        result = original_encode(self, inputs)
        result['stream_final_sense_mask'] = align_final_mask(result['labels'], plan, mapping)
        if os.environ.get('STREAMO_IGNORE_SILENCE_BEFORE_ANSWER', '0') == '1':
            result['stream_ignore_tag_mask'] = align_ignore_mask(
                result['labels'], silence_before_answer_plan(inputs.messages), mapping)
        return result

    def collate(self, batch, **kwargs):
        masks = [item.get('stream_final_sense_mask') for item in batch]
        ignores = [item.get('stream_ignore_tag_mask') for item in batch]
        clean = [{k: v for k, v in item.items()
                  if k not in ('stream_final_sense_mask', 'stream_ignore_tag_mask')} for item in batch]
        result = original_collate(self, clean, **kwargs)
        if os.environ.get('STREAMO_IGNORE_SILENCE_BEFORE_ANSWER', '0') == '1':
            # Fail loudly rather than train without the mask (for example on cached encodings).
            if any(mask is None for mask in ignores):
                raise ValueError('STREAMO_IGNORE_SILENCE_BEFORE_ANSWER=1 but an example has no ignore mask')
            labels = result['labels']
            original_labels = labels.clone()
            ignored = 0
            for i, (item, mask) in enumerate(zip(clean, ignores)):
                length = len(mask)
                offset = labels.shape[-1] - length if self.padding_side == 'left' else 0
                expected = torch.as_tensor(item['labels'], device=labels.device)
                if not torch.equal(labels[i, offset:offset + length], expected):
                    raise ValueError('Collator changed label order or length')
                chosen = torch.tensor(mask, dtype=torch.bool, device=labels.device)
                labels[i, offset:offset + length] = labels[i, offset:offset + length].masked_fill(chosen, -100)
                ignored += int(chosen.sum())
            result['stream_ignored_tags'] = torch.tensor([ignored])
        else:
            original_labels = None
        if not any(mask is not None for mask in masks):
            return result
        if any(mask is None for mask in masks):
            raise ValueError('Mixed masked/unmasked training examples')
        labels = result['labels']
        aligned = torch.zeros_like(labels, dtype=torch.bool)
        for i, (item, mask) in enumerate(zip(clean, masks)):
            length = len(mask)
            offset = labels.shape[-1] - length if self.padding_side == 'left' else 0
            expected = torch.as_tensor(item['labels'], device=labels.device)
            reference = labels if original_labels is None else original_labels
            if not torch.equal(reference[i, offset:offset + length], expected):
                raise ValueError('Collator changed label order or length')
            aligned[i, offset:offset + length] = torch.tensor(mask, device=labels.device)
        result['stream_final_sense_mask'] = aligned
        return result

    def compute(self, model, inputs, *args, **kwargs):
        mask = inputs.pop('stream_final_sense_mask', None)
        ignored_tags = inputs.pop('stream_ignored_tags', None)
        if ignored_tags is not None:
            base._update_custom_metric(self, 'ignored_silence_tags', ignored_tags.float().sum())
        if inputs.get('logits_to_keep') is not None:
            raise ValueError('Set use_logits_to_keep=false to preserve mask alignment')
        if getattr(self.args, 'average_tokens_across_devices', False):
            raise ValueError('Per-example mean objective requires average_tokens_across_devices=false')
        custom_loss = inputs.get('compute_loss_func')
        self._stream_final_sense_mask = mask
        try:
            result = original_compute(self, model, inputs, *args, **kwargs)
            value = result[0] if isinstance(result, tuple) else result
            if not torch.isfinite(value).all():
                raise FloatingPointError('Non-finite training loss; refusing optimizer update')
            # Transformers 5.5 does not divide custom losses by accumulation
            # steps; it also disables DeepSpeed's scale_wrt_gas. Our loss is a
            # per-example mean, not a sum divided by num_items_in_batch.
            accumulation = getattr(self, 'current_gradient_accumulation_steps', 1)
            if custom_loss is not None and model.training and accumulation > 1:
                from accelerate.utils import DistributedType
                is_deepspeed = getattr(self.accelerator, 'distributed_type', None) == DistributedType.DEEPSPEED
                if not is_deepspeed and getattr(self.accelerator, 'gradient_accumulation_steps', 1) != 1:
                    raise ValueError('Unexpected additional Accelerate accumulation scaling')
                if isinstance(result, tuple):
                    result = (result[0] / accumulation, result[1])
                else:
                    result = result / accumulation
            return result
        finally:
            self._stream_final_sense_mask = None

    Template._encode_truncated = encode
    Template.data_collator = collate
    Seq2SeqTrainer.compute_loss = compute
    Template._streamoda_loss_hooks = True

    # Freeze sample identity after media/length filtering and before lazy access.
    # Swift's strict mode must be enabled: later encode errors must abort, not
    # silently substitute a random row via LazyLLMDataset.
    from swift.llm.train.sft import SwiftSft
    from swift.llm.dataset.utils import EncodePreprocessor
    from swift.llm.template import MaxLengthError
    original_preprocess = EncodePreprocessor.preprocess

    def preprocess(self, row):
        try:
            if self.pre_tokenize and os.environ.get('STREAMO_METADATA_LENGTH', '0') == '1':
                with metadata_length_context(self.template):
                    return original_preprocess(self, row)
            return original_preprocess(self, row)
        except MaxLengthError as exc:
            if os.environ.get('STREAMO_RECORD_ACCEPTED_DATASET', '0') != '1':
                raise
            directory = Path(os.environ['STREAMO_FILTER_LOG_DIR'])
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f'length_exclusions.{os.getpid()}.jsonl').open('a') as f:
                f.write(json.dumps(dict(channel=row.get('channel'), reason=str(exc))) + '\n')
            return None

    EncodePreprocessor.preprocess = preprocess
    original_postprocess = SwiftSft._post_process_datasets

    def postprocess(self, datasets):
        if os.environ.get('STREAMO_RECORD_ACCEPTED_DATASET', '0') == '1':
            if not self.args.strict or self.args.lazy_tokenize:
                raise ValueError('Fixed sample order requires strict=true and lazy_tokenize=false')
            dataset = datasets[0]
            ids = list(dataset['channel'])
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate or missing sample identity in accepted dataset')
            minimum_rows = int(os.environ.get('STREAMO_MIN_ACCEPTED_ROWS', '0'))
            if len(ids) < minimum_rows:
                raise ValueError(f'Unexpected corpus attrition: {len(ids)} accepted, minimum {minimum_rows}; inspect exclusions')
            content = ''.join(str(x) + '\n' for x in ids)
            digest = hashlib.sha256(content.encode()).hexdigest()
            expected = os.environ.get('STREAMO_EXPECTED_ACCEPTED_IDS_SHA256')
            if expected and digest != expected:
                raise ValueError('Accepted sample set/order differs from the expected training data')
            if int(os.environ.get('RANK', '0')) == 0:
                out = Path(self.args.output_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / 'accepted_ids.txt').write_text(content)
                (out / 'accepted_dataset.json').write_text(json.dumps(dict(
                    rows=len(ids), unique_ids=len(set(ids)), accepted_ids_sha256=digest,
                    dataset_fingerprint=getattr(dataset, '_fingerprint', None)), indent=2) + '\n')
        return original_postprocess(self, datasets)

    SwiftSft._post_process_datasets = postprocess


if os.environ.get('STREAMO_INSTALL_SWIFT_HOOKS', '0') == '1':
    install_swift_hooks()
