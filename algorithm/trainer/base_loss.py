"""Local loss plugin for StreamoAdaptive 2.0 training.

This copy is self-contained under streamoadaptive2.0/training and uses the
new Qwen-compatible control tokens:

  <|sense_hi|>, <|sense_lo|>
  <|silence|>, <|start|>, <|append|>, <|carry|>
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch
import torch.nn.functional as F

SENSE_TOKEN_STRINGS = ("<|sense_hi|>", "<|sense_lo|>")
TAG_TOKEN_STRINGS = ("<|silence|>", "<|start|>", "<|append|>", "<|carry|>")


def _shift_targets(outputs, labels):
    logits = outputs.logits.float()
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:].to(logits.device)
    mask = shift_labels != -100
    return shift_logits[mask], shift_labels[mask]


def _per_token_loss(outputs, labels):
    shift_logits, shift_labels = _shift_targets(outputs, labels)
    if shift_labels.numel() == 0:
        return shift_logits.new_zeros((0,), dtype=torch.float32)
    return F.cross_entropy(shift_logits, shift_labels, reduction="none")


def _dedupe_token_ids(token_ids):
    return list(dict.fromkeys(token_ids))


def _resolve_single_token_id(tokenizer, token_str):
    try:
        token_ids = tokenizer.encode(token_str, add_special_tokens=False)
    except Exception as exc:
        print(f"Warning: failed to encode {token_str}: {exc}")
        return None

    if not token_ids:
        print(f"Warning: no token ids found for {token_str}")
        return None
    if len(token_ids) != 1:
        print(f"Warning: {token_str} tokenizes to {token_ids}, expected one id; skipping")
        return None
    return token_ids[0]


def _resolve_token_group(tokenizer, token_strings):
    token_ids = []
    for token_str in token_strings:
        token_id = _resolve_single_token_id(tokenizer, token_str)
        if token_id is not None:
            token_ids.append(token_id)
    return _dedupe_token_ids(token_ids)


def _get_tokenizer_from_trainer(trainer=None):
    if trainer is None:
        return None

    candidates = [
        getattr(trainer, "processing_class", None),
        getattr(trainer, "tokenizer", None),
    ]
    processing_class = candidates[0]
    if processing_class is not None:
        candidates.append(getattr(processing_class, "tokenizer", None))

    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "encode"):
            return candidate
    return None


def _resolve_stream_token_groups(trainer=None):
    tokenizer = _get_tokenizer_from_trainer(trainer)
    if tokenizer is None:
        print("Warning: tokenizer not available, cannot dynamically get special token IDs")
        return {"sense": [], "tag": []}

    return {
        "sense": _resolve_token_group(tokenizer, SENSE_TOKEN_STRINGS),
        "tag": _resolve_token_group(tokenizer, TAG_TOKEN_STRINGS),
    }


def _resolve_stream_token_maps(trainer=None):
    if trainer is not None and hasattr(trainer, "_stream_token_maps"):
        return trainer._stream_token_maps

    tokenizer = _get_tokenizer_from_trainer(trainer)
    if tokenizer is None:
        print("Warning: tokenizer not available, cannot dynamically get special token IDs")
        return {"sense": {}, "tag": {}}

    token_maps = {
        "sense": {
            token_str: token_id
            for token_str in SENSE_TOKEN_STRINGS
            if (token_id := _resolve_single_token_id(tokenizer, token_str)) is not None
        },
        "tag": {
            token_str: token_id
            for token_str in TAG_TOKEN_STRINGS
            if (token_id := _resolve_single_token_id(tokenizer, token_str)) is not None
        },
    }
    if trainer is not None:
        trainer._stream_token_maps = token_maps
    return token_maps


def _require_stream_token_groups(sense_tokens, tag_tokens):
    if not sense_tokens or not tag_tokens:
        raise RuntimeError(
            "LOSS_TYPE=stream requires all sensing/discourse control tokens to be registered "
            "as single tokenizer tokens. Could not resolve sense/tag token ids."
        )


def _token_membership_mask(labels, token_ids):
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for token_id in token_ids:
        mask |= labels == token_id
    return mask


def _focal_group_weights(pt, targets, group_mask, gamma=2.0, alpha=0.75, auto_alpha=False):
    weights = pt.new_zeros((int(group_mask.sum().item()),), dtype=torch.float32)
    if weights.numel() == 0:
        return weights

    group_pt = pt[group_mask]
    weights = torch.pow(1.0 - group_pt, gamma)

    if auto_alpha:
        group_targets = targets[group_mask]
        unique_tokens, counts = torch.unique(group_targets, return_counts=True)
        total_count = counts.sum().float()
        alphas = (total_count / counts.float()) / len(unique_tokens)

        token_alphas = torch.ones_like(weights, dtype=torch.float32)
        for token, alpha in zip(unique_tokens, alphas):
            token_alphas[group_targets == token] = alpha.to(token_alphas.dtype)
        weights = token_alphas * weights
    elif alpha is not None:
        weights = float(alpha) * weights

    return weights


def _parse_multiplier_env(name: str, defaults: dict[str, float]) -> dict[str, float]:
    """Parse TOKEN=MULT[,TOKEN=MULT...] while keeping useful defaults."""

    values = dict(defaults)
    raw = os.environ.get(name, "").strip()
    if not raw:
        return values

    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            print(f"Warning: ignoring malformed {name} entry {part!r}; expected TOKEN=MULT")
            continue
        token, value = part.split("=", 1)
        token = token.strip()
        try:
            values[token] = float(value)
        except ValueError:
            print(f"Warning: ignoring malformed {name} multiplier {part!r}")
    return values


def _token_multipliers_from_strings(token_map: dict[str, int], multipliers: dict[str, float]) -> dict[int, float]:
    return {
        token_map[token_str]: float(multiplier)
        for token_str, multiplier in multipliers.items()
        if token_str in token_map
    }


def _apply_token_multipliers(weights, targets, group_mask, token_multipliers: dict[int, float] | None):
    if not token_multipliers:
        return weights

    group_targets = targets[group_mask]
    out = weights.clone()
    for token_id, multiplier in token_multipliers.items():
        out[group_targets == int(token_id)] *= float(multiplier)
    return out


_AUX_POS_WEIGHT_SPEECH = float(os.environ.get("STREAMO_AUX_POS_WEIGHT_SPEECH", "24.0"))
_AUX_POS_WEIGHT_START = float(os.environ.get("STREAMO_AUX_POS_WEIGHT_START", "47.0"))


def _silence_margin_loss(
    shift_logits,
    shift_labels,
    tag_token_map: dict[str, int] | None,
    margin: float = 5.0,
):
    """Hinge: at speech-target positions, force z_silence < z_target - margin.

    Direct counter-pressure on the silence head where the model has been trained
    to keep silence dominant. Plain CE only pushes z_target up; this also pushes
    z_silence down by the same amount on the supervised positions.
    """

    tag_token_map = tag_token_map or {}
    if "<|silence|>" not in tag_token_map:
        return shift_logits.new_zeros(())
    speech_strs = ("<|start|>", "<|append|>", "<|carry|>")
    speech_ids = [int(tag_token_map[s]) for s in speech_strs if s in tag_token_map]
    if not speech_ids:
        return shift_logits.new_zeros(())

    silence_id = int(tag_token_map["<|silence|>"])
    speech_mask = _token_membership_mask(shift_labels, speech_ids)
    if not speech_mask.any():
        return shift_logits.new_zeros(())

    speech_logits = shift_logits[speech_mask]
    speech_targets = shift_labels[speech_mask].long()

    z_silence = speech_logits[:, silence_id]
    arange_idx = torch.arange(speech_logits.size(0), device=speech_logits.device)
    z_target = speech_logits[arange_idx, speech_targets]

    return F.relu(z_silence - z_target + float(margin)).mean()


def _binary_same_logit_aux_losses(
    shift_logits,
    shift_labels,
    tag_token_map: dict[str, int] | None,
    balanced: bool = True,
):
    """Auxiliary transition losses on the LM tag logits, BCE with fixed pos_weight.

    Constant pos_weight (corpus-derived) keeps the rare-class signal alive even on
    batches that contain only <|silence|>: every silence token contributes a small
    push that suppresses the start/speech log-odds, instead of zero gradient.
    """

    del balanced  # kept for API compatibility; pos_weight handles imbalance
    tag_token_map = tag_token_map or {}
    required = ("<|silence|>", "<|start|>", "<|append|>", "<|carry|>")
    if any(token_str not in tag_token_map for token_str in required):
        zero = shift_logits.new_zeros(())
        return zero, zero

    tag_ids = [int(tag_token_map[token_str]) for token_str in required]
    tag_mask = _token_membership_mask(shift_labels, tag_ids)
    if not tag_mask.any():
        zero = shift_logits.new_zeros(())
        return zero, zero

    tag_targets = shift_labels[tag_mask]
    tag_logits = shift_logits[tag_mask][:, tag_ids]
    z_silence, z_start, z_append, z_carry = tag_logits.unbind(dim=-1)

    z_speech = torch.logsumexp(torch.stack((z_start, z_append, z_carry), dim=-1), dim=-1)
    speech_logodds = z_speech - z_silence
    speech_target = (tag_targets != int(tag_token_map["<|silence|>"])).float()
    speech_loss = F.binary_cross_entropy_with_logits(
        speech_logodds,
        speech_target,
        pos_weight=speech_logodds.new_tensor(_AUX_POS_WEIGHT_SPEECH),
    )

    z_non_start = torch.logsumexp(torch.stack((z_silence, z_append, z_carry), dim=-1), dim=-1)
    start_logodds = z_start - z_non_start
    start_target = (tag_targets == int(tag_token_map["<|start|>"])).float()
    start_loss = F.binary_cross_entropy_with_logits(
        start_logodds,
        start_target,
        pos_weight=start_logodds.new_tensor(_AUX_POS_WEIGHT_START),
    )

    return speech_loss, start_loss


def _focal_group_mean(ce_loss, pt, targets, group_mask, gamma=2.0, alpha=0.75, auto_alpha=False):
    if not group_mask.any():
        return ce_loss.new_zeros(())

    group_ce = ce_loss[group_mask]
    weights = _focal_group_weights(
        pt,
        targets,
        group_mask,
        gamma=gamma,
        alpha=alpha,
        auto_alpha=auto_alpha,
    )
    return (weights * group_ce).mean()


def _update_custom_metric(trainer, name, value):
    if trainer is None:
        return

    value = value.detach().float()
    mode = "train" if getattr(getattr(trainer, "model", None), "training", False) else "eval"
    custom_metrics = getattr(trainer, "custom_metrics", None)
    if isinstance(custom_metrics, dict) and mode in custom_metrics:
        custom_metrics[mode][name].update(value)
        return

    metric_sums = getattr(trainer, "_stream_loss_metric_sums", None)
    metric_counts = getattr(trainer, "_stream_loss_metric_counts", None)
    if metric_sums is None:
        metric_sums = {}
        trainer._stream_loss_metric_sums = metric_sums
    if metric_counts is None:
        metric_counts = {}
        trainer._stream_loss_metric_counts = metric_counts

    metric_sums[name] = metric_sums.get(name, torch.zeros_like(value)) + value
    metric_counts[name] = metric_counts.get(name, torch.zeros_like(value)) + 1.0


def _masked_mean(values, mask):
    if not mask.any():
        return values.new_zeros(())
    return values[mask].mean()


def cross_entropy_loss_func(outputs, labels, num_items_in_batch=None, **kwargs):
    del num_items_in_batch, kwargs
    token_loss = _per_token_loss(outputs, labels)
    if token_loss.numel() == 0:
        return outputs.logits.new_zeros(())
    return token_loss.mean()


def stream_focal_loss(
    outputs,
    labels,
    special_tokens=None,
    sense_tokens=None,
    tag_tokens=None,
    gamma=2.0,
    auto_alpha=True,
    num_items_in_batch=None,
    trainer=None,
    **kwargs,
):
    """Original Streamo-style focal CE for control tokens.

    This keeps the paper/plugin behavior: ordinary CE on every supervised
    assistant token, with focal reweighting only on control tokens.  Unlike the
    original single special-token bucket, Streamo-adaptive resolves the control
    tokens as two groups (sensing and discourse tags) and balances each group
    independently.
    """

    del num_items_in_batch, kwargs
    shift_logits, shift_labels = _shift_targets(outputs, labels)
    if shift_labels.numel() == 0:
        return shift_logits.new_zeros(())

    if special_tokens is None and (sense_tokens is None or tag_tokens is None):
        token_groups = _resolve_stream_token_groups(trainer)
        if sense_tokens is None:
            sense_tokens = token_groups["sense"]
        if tag_tokens is None:
            tag_tokens = token_groups["tag"]

    if special_tokens is not None:
        sense_tokens = _dedupe_token_ids(special_tokens or [])
        tag_tokens = []
    else:
        sense_tokens = _dedupe_token_ids(sense_tokens or [])
        tag_tokens = _dedupe_token_ids(tag_tokens or [])

    if not sense_tokens and not tag_tokens:
        raise RuntimeError(
            "LOSS_TYPE=stream_focal requires control tokens to be registered as single tokenizer tokens."
        )

    ce_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    pt = torch.exp(-ce_loss)
    weights = torch.ones_like(ce_loss, dtype=torch.float32)

    if sense_tokens:
        is_sense = _token_membership_mask(shift_labels, sense_tokens)
        if is_sense.any():
            weights[is_sense] = _focal_group_weights(
                pt,
                shift_labels,
                is_sense,
                gamma=gamma,
                auto_alpha=auto_alpha,
            )

    if tag_tokens:
        is_tag = _token_membership_mask(shift_labels, tag_tokens)
        if is_tag.any():
            weights[is_tag] = _focal_group_weights(
                pt,
                shift_labels,
                is_tag,
                gamma=gamma,
                auto_alpha=auto_alpha,
            )

    return (weights * ce_loss).mean()



def _plain_token_ids(trainer=None):
    """Ids of the space after the sensing token, the end-of-turn token and the newline (not answer words)."""
    if trainer is not None and hasattr(trainer, "_stream_plain_ids"):
        return trainer._stream_plain_ids
    tokenizer = _get_tokenizer_from_trainer(trainer)
    if tokenizer is None:
        return []
    probe = tokenizer.encode("<|sense_hi|> <|silence|>", add_special_tokens=False)
    ids = [probe[1]] if len(probe) == 3 else []
    for text in ("<|im_end|>", "\n"):
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
    if trainer is not None:
        trainer._stream_plain_ids = ids
    return ids


def stream_aura_tag_loss(
    outputs,
    labels,
    num_items_in_batch=None,
    trainer=None,
    **kwargs,
):
    """Sense focal loss plus AURA-style silent/speech balancing.

    Sensing stays focal-balanced between <|sense_hi|>/<|sense_lo|>.
    Silence is downweighted per sample by 1 / N_silence. Real
    answers begin with <|start|> immediately after a sense token. That start
    decision gets extra pressure and a margin against <|silence|> so generation
    does not collapse to silence.
    """

    del num_items_in_batch, kwargs
    logits = outputs.logits.float()
    shift_logits_full = logits[..., :-1, :]
    shift_labels_full = labels[..., 1:].to(logits.device)
    prev_labels_full = labels[..., :-1].to(logits.device)
    valid_mask = shift_labels_full != -100
    if not valid_mask.any():
        return logits.new_zeros(())

    shift_logits = shift_logits_full[valid_mask]
    shift_labels = shift_labels_full[valid_mask]
    ce_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    pt = torch.exp(-ce_loss)
    weights_full = torch.ones_like(shift_labels_full, dtype=torch.float32, device=logits.device)

    token_maps = _resolve_stream_token_maps(trainer)
    sense_tokens = _dedupe_token_ids(token_maps["sense"].values())
    tag_map = token_maps["tag"]
    tag_tokens = _dedupe_token_ids(tag_map.values())
    _require_stream_token_groups(sense_tokens, tag_tokens)

    # Keep sensing as focal: it is relevance/routing, not silent-vs-speech.
    sense_mask_full = _token_membership_mask(shift_labels_full, sense_tokens)
    tag_mask_full = _token_membership_mask(shift_labels_full, tag_tokens)
    sense_mask_flat = _token_membership_mask(shift_labels, sense_tokens)
    if sense_mask_flat.any():
        sense_weights = _focal_group_weights(
            pt,
            shift_labels,
            sense_mask_flat,
            gamma=float(os.environ.get("STREAMO_GAMMA_SENSE", "2.0")),
            auto_alpha=True,
        )
        weights_flat = weights_full[valid_mask]
        weights_flat[sense_mask_flat] = sense_weights
        weights_full[valid_mask] = weights_flat

    silence_id = int(tag_map["<|silence|>"])
    speech_defaults = {
        "<|start|>": 4.0,
        "<|append|>": 8.0,
        "<|carry|>": 4.0,
    }
    speech_ids = [
        int(tag_map[token_str])
        for token_str in ("<|start|>", "<|append|>", "<|carry|>")
        if token_str in tag_map
    ]
    speech_multipliers = _token_multipliers_from_strings(
        tag_map,
        _parse_multiplier_env("STREAMO_SPEECH_TAG_MULTIPLIERS", speech_defaults),
    )
    silence_multiplier = float(os.environ.get("STREAMO_SILENCE_MULTIPLIER", "1.0"))
    silence_mode = os.environ.get("STREAMO_SILENCE_WEIGHT_MODE", "per_clip")
    if silence_mode not in ("per_clip", "per_frame"):
        raise ValueError(f"Unknown STREAMO_SILENCE_WEIGHT_MODE: {silence_mode}")
    direct_speech_multiplier = float(os.environ.get("STREAMO_DIRECT_SPEECH_MULTIPLIER", "8.0"))

    # AURA-style per-sample balancing: all silence tags in a row contribute
    # roughly one unit of pressure instead of dominating every row.
    for row_idx in range(shift_labels_full.shape[0]):
        row_valid = valid_mask[row_idx]
        row_labels = shift_labels_full[row_idx]
        silence_mask = row_valid & (row_labels == silence_id)
        n_silence = int(silence_mask.sum().item())
        if n_silence > 0:
            # per_clip: all silent frames of a clip share one unit of weight.
            # per_frame: every silent frame weighs silence_multiplier, like any other token.
            weights_full[row_idx][silence_mask] = (
                silence_multiplier if silence_mode == "per_frame" else silence_multiplier / float(n_silence))
        for token_id, multiplier in speech_multipliers.items():
            speech_mask = row_valid & (row_labels == int(token_id))
            if speech_mask.any():
                weights_full[row_idx][speech_mask] = float(multiplier)

    # Rendered chat text contains a normal space between the sense token and
    # the speech tag. Apply the anti-silence decision loss directly on the
    # actual speech tag token, not on the intervening space.
    speech_tag_mask_full = _token_membership_mask(shift_labels_full, speech_ids)
    direct_speech_decision_mask_full = valid_mask & speech_tag_mask_full
    if direct_speech_decision_mask_full.any():
        current = weights_full[direct_speech_decision_mask_full]
        floor = torch.full_like(current, direct_speech_multiplier)
        weights_full[direct_speech_decision_mask_full] = torch.maximum(current, floor)

    weights = weights_full[valid_mask]
    _update_custom_metric(trainer, "aura_tag_weight_mean", weights.mean())
    _update_custom_metric(trainer, "weight_mean", weights.mean())

    tag_mask_flat = tag_mask_full[valid_mask]
    speech_tag_mask_flat = _token_membership_mask(shift_labels, speech_ids)
    silence_mask_flat = shift_labels == silence_id
    text_mask_flat = ~(sense_mask_flat | tag_mask_flat)
    direct_speech_decision_mask_flat = direct_speech_decision_mask_full[valid_mask]

    direct_speech_margin = logits.new_zeros(())
    if direct_speech_decision_mask_full.any():
        decision_logits = shift_logits_full[direct_speech_decision_mask_full]
        decision_labels = shift_labels_full[direct_speech_decision_mask_full]
        target_logits = decision_logits.gather(1, decision_labels.unsqueeze(1)).squeeze(1)
        silence_logits = decision_logits[:, silence_id]
        margin = float(os.environ.get("STREAMO_DIRECT_SPEECH_MARGIN", "1.0"))
        direct_speech_margin = F.softplus(silence_logits - target_logits + margin).mean()

    _update_custom_metric(trainer, "text_ce", _masked_mean(ce_loss, text_mask_flat))
    _update_custom_metric(trainer, "sense_ce", _masked_mean(ce_loss, sense_mask_flat))
    _update_custom_metric(trainer, "tag_ce", _masked_mean(ce_loss, tag_mask_flat))
    _update_custom_metric(trainer, "silence_ce", _masked_mean(ce_loss, silence_mask_flat))
    start_id = int(tag_map["<|start|>"]) if "<|start|>" in tag_map else -1
    start_decision_mask_flat = direct_speech_decision_mask_flat & (shift_labels == start_id)
    _update_custom_metric(trainer, "speech_tag_ce", _masked_mean(ce_loss, speech_tag_mask_flat))
    _update_custom_metric(trainer, "start_decision_ce", _masked_mean(ce_loss, start_decision_mask_flat))
    _update_custom_metric(trainer, "start_decision_margin", direct_speech_margin)
    _update_custom_metric(trainer, "direct_speech_decision_ce", _masked_mean(ce_loss, direct_speech_decision_mask_flat))
    _update_custom_metric(trainer, "direct_speech_decision_margin", direct_speech_margin)
    # Decision accuracies and the answer-word loss, logged only (no effect on the loss).
    with torch.no_grad():
        correct = (shift_logits.argmax(dim=-1) == shift_labels).float()
        if silence_mask_flat.any():
            _update_custom_metric(trainer, "silence_acc", correct[silence_mask_flat].mean())
        if start_decision_mask_flat.any():
            _update_custom_metric(trainer, "start_acc", correct[start_decision_mask_flat].mean())
        plain_ids = _plain_token_ids(trainer)
        if plain_ids:
            word_mask_flat = text_mask_flat & ~_token_membership_mask(shift_labels, plain_ids)
            if word_mask_flat.any():
                _update_custom_metric(trainer, "answer_word_ce", ce_loss[word_mask_flat].mean())
                _update_custom_metric(trainer, "answer_word_acc", correct[word_mask_flat].mean())
    direct_speech_margin_lambda = float(os.environ.get("STREAMO_DIRECT_SPEECH_MARGIN_LAMBDA", "1.0"))
    return (weights * ce_loss).mean() + direct_speech_margin_lambda * direct_speech_margin


def stream_loss(
    outputs,
    labels,
    num_items_in_batch=None,
    trainer=None,
    **kwargs,
):
    """Balance silence and speech control tags for the stream loss."""

    return stream_aura_tag_loss(
        outputs,
        labels,
        num_items_in_batch=num_items_in_batch,
        trainer=trainer,
        **kwargs,
    )



def stream_split_loss(
    outputs,
    labels,
    sense_tokens=None,
    tag_tokens=None,
    gamma_sense=1.0,
    gamma_tag=2.0,
    alpha_sense=0.75,
    alpha_tag=0.75,
    lambda_text=1.0,
    lambda_sense=1.0,
    lambda_tag=1.0,
    auto_alpha=False,
    sense_token_multipliers=None,
    tag_token_multipliers=None,
    tag_token_map=None,
    lambda_speech=0.0,
    lambda_start=0.0,
    lambda_margin=0.0,
    margin=5.0,
    num_items_in_batch=None,
    trainer=None,
    **kwargs,
):
    """Streamo-style weighted CE with separate focal weights for sense/tag tokens."""

    del kwargs
    shift_logits, shift_labels = _shift_targets(outputs, labels)
    if shift_labels.numel() == 0:
        return shift_logits.new_zeros(())

    if sense_tokens is None or tag_tokens is None:
        token_groups = _resolve_stream_token_groups(trainer)
        if sense_tokens is None:
            sense_tokens = token_groups["sense"]
        if tag_tokens is None:
            tag_tokens = token_groups["tag"]

    sense_tokens = _dedupe_token_ids(sense_tokens or [])
    tag_tokens = _dedupe_token_ids(tag_tokens or [])
    _require_stream_token_groups(sense_tokens, tag_tokens)

    ce_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    pt = torch.exp(-ce_loss)

    is_sense = _token_membership_mask(shift_labels, sense_tokens)
    is_tag = _token_membership_mask(shift_labels, tag_tokens)
    is_text = ~(is_sense | is_tag)

    weights = torch.ones_like(ce_loss, dtype=torch.float32)
    if is_sense.any():
        weights[is_sense] = _focal_group_weights(
            pt,
            shift_labels,
            is_sense,
            gamma=gamma_sense,
            alpha=alpha_sense,
            auto_alpha=auto_alpha,
        )
        weights[is_sense] = _apply_token_multipliers(
            weights[is_sense],
            shift_labels,
            is_sense,
            sense_token_multipliers,
        )
    if is_tag.any():
        weights[is_tag] = _focal_group_weights(
            pt,
            shift_labels,
            is_tag,
            gamma=gamma_tag,
            alpha=alpha_tag,
            auto_alpha=auto_alpha,
        )
        weights[is_tag] = _apply_token_multipliers(
            weights[is_tag],
            shift_labels,
            is_tag,
            tag_token_multipliers,
        )

    text_loss = ce_loss[is_text].mean() if is_text.any() else ce_loss.new_zeros(())
    sense_loss = (weights[is_sense] * ce_loss[is_sense]).mean() if is_sense.any() else ce_loss.new_zeros(())
    tag_loss = (weights[is_tag] * ce_loss[is_tag]).mean() if is_tag.any() else ce_loss.new_zeros(())

    _update_custom_metric(trainer, "text_ce_loss", text_loss)
    _update_custom_metric(trainer, "sense_focal_loss", sense_loss)
    _update_custom_metric(trainer, "tag_focal_loss", tag_loss)

    weights[is_text] *= float(lambda_text)
    weights[is_sense] *= float(lambda_sense)
    weights[is_tag] *= float(lambda_tag)
    weighted_loss = weights * ce_loss

    if num_items_in_batch is None:
        num_items_in_batch = shift_labels.numel()
    denominator = torch.as_tensor(num_items_in_batch, device=weighted_loss.device, dtype=weighted_loss.dtype)
    denominator = denominator.clamp_min(1.0)
    loss = weighted_loss.sum() / denominator

    if lambda_speech or lambda_start:
        balanced_binary_aux = os.environ.get("STREAMO_BALANCED_BINARY_AUX", "1").strip() == "1"
        speech_loss, start_loss = _binary_same_logit_aux_losses(
            shift_logits,
            shift_labels,
            tag_token_map,
            balanced=balanced_binary_aux,
        )
        _update_custom_metric(trainer, "speech_vs_silence_loss", speech_loss)
        _update_custom_metric(trainer, "start_trigger_loss", start_loss)
        loss = loss + float(lambda_speech) * speech_loss + float(lambda_start) * start_loss

    if lambda_margin:
        margin_loss = _silence_margin_loss(shift_logits, shift_labels, tag_token_map, margin=margin)
        _update_custom_metric(trainer, "silence_margin_loss", margin_loss)
        loss = loss + float(lambda_margin) * margin_loss

    return loss


def stream_balanced_loss(
    outputs,
    labels,
    num_items_in_batch=None,
    trainer=None,
    **kwargs,
):
    """Class-balanced stream loss for sparse control-token transitions.

    This keeps the split text/sense/tag structure, but adds two things that the
    plain stream loss intentionally did not do:
    - fixed per-token class weights inside the sense/tag buckets;
    - optional global lambdas for text/sense/tag scale.

    Compute the multipliers with compute_control_token_weights.py and pass:
      STREAMO_TAG_TOKEN_MULTIPLIERS='<|silence|>=...,<|start|>=...,...'
      STREAMO_SENSE_TOKEN_MULTIPLIERS='<|sense_hi|>=...,<|sense_lo|>=...'
    """

    token_maps = _resolve_stream_token_maps(trainer)
    tag_multipliers = _token_multipliers_from_strings(
        token_maps["tag"],
        _parse_multiplier_env(
            "STREAMO_TAG_TOKEN_MULTIPLIERS",
            {
                "<|silence|>": 1.0,
                "<|start|>": 1.0,
                "<|append|>": 1.0,
                "<|carry|>": 1.0,
            },
        ),
    )
    sense_multipliers = _token_multipliers_from_strings(
        token_maps["sense"],
        _parse_multiplier_env(
            "STREAMO_SENSE_TOKEN_MULTIPLIERS",
            {
                "<|sense_hi|>": 1.0,
                "<|sense_lo|>": 1.0,
            },
        ),
    )

    return stream_split_loss(
        outputs,
        labels,
        gamma_sense=float(os.environ.get("STREAMO_GAMMA_SENSE", 1.0)),
        gamma_tag=float(os.environ.get("STREAMO_GAMMA_TAG", 0.0)),
        alpha_sense=1.0,
        alpha_tag=1.0,
        lambda_text=float(os.environ.get("STREAMO_LAMBDA_TEXT", 1.0)),
        lambda_sense=float(os.environ.get("STREAMO_LAMBDA_SENSE", 1.0)),
        lambda_tag=float(os.environ.get("STREAMO_LAMBDA_TAG", 3.0)),
        auto_alpha=False,
        sense_token_multipliers=sense_multipliers,
        tag_token_multipliers=tag_multipliers,
        tag_token_map=token_maps["tag"],
        lambda_speech=float(os.environ.get("STREAMO_LAMBDA_SPEECH", 2.0)),
        lambda_start=float(os.environ.get("STREAMO_LAMBDA_START", 5.0)),
        lambda_margin=float(os.environ.get("STREAMO_LAMBDA_MARGIN", 1.0)),
        margin=float(os.environ.get("STREAMO_MARGIN", 5.0)),
        num_items_in_batch=num_items_in_batch,
        trainer=trainer,
        **kwargs,
    )


loss_mapping = {
    "cross_entropy": cross_entropy_loss_func,
    "stream": stream_loss,
    "stream_aura_tags": stream_loss,
    "stream_balanced": stream_balanced_loss,
    "stream_focal": stream_focal_loss,
    "stream_split": stream_split_loss,
}


def _register_local_losses():
    try:
        from swift.plugin.loss import loss_mapping as swift_loss_mapping
    except Exception as exc:
        print(f"Warning: failed to import swift loss mapping for local registration: {exc}")
        return

    swift_loss_mapping.update(loss_mapping)


_register_local_losses()


def get_loss_func(loss_type: Optional[str]) -> Optional[Callable]:
    if loss_type is None:
        return None
    return loss_mapping[loss_type]
