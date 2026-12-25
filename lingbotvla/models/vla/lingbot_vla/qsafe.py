# Copyright 2026 Ant Group Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-arm risk prediction and globally normalized masked cross-entropy."""

import torch
from torch import nn
from torch.nn import functional as F

from lingbotvla.utils.qsafe_contract import DEFAULT_QSAFE_LOSS_MODE, RISK_CLASSES


class Qsafe(nn.Module):
    def __init__(self, width, tokens_per_arm=4, hidden_size=256):
        super().__init__()
        if tokens_per_arm < 1 or hidden_size < 1:
            raise ValueError("Qsafe dimensions must be positive")
        self.tokens_per_arm = tokens_per_arm
        num_classes = len(RISK_CLASSES)
        self.queries = nn.Embedding(2 * tokens_per_arm, width)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, hidden_size),
                    nn.LayerNorm(hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, num_classes),
                )
                for _ in range(2)
            ]
        )

    @property
    def num_tokens(self):
        return 2 * self.tokens_per_arm

    def embed(self, batch_size):
        # Use module.forward (not direct weight access), compatible with FSDP hooks.
        ids = torch.arange(self.num_tokens, device=self.queries.weight.device)
        return self.queries(ids).unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, hidden):
        tokens = hidden[:, -self.num_tokens :].reshape(hidden.shape[0], 2, self.tokens_per_arm, -1)
        pooled = tokens.mean(dim=2)
        return torch.stack(
            [head(pooled[:, arm].to(head[0].weight.dtype)) for arm, head in enumerate(self.heads)], dim=1
        ).float()


def validate_phase_loss_config(loss_mode: str) -> None:
    if loss_mode not in ("raw", "class_balanced"):
        raise ValueError("qsafe_loss_mode must be raw or class_balanced")


def phase_target_labels(labels, valid):
    """Validate the required int64/bool pair. Unknown is exactly (-1, false)."""
    if labels is None or valid is None:
        raise ValueError("Qsafe training requires arm_phase_labels and arm_phase_valid_mask")
    if labels.ndim != 2 or labels.shape[1] != 2 or valid.shape != labels.shape:
        raise ValueError("Qsafe expects labels/mask[B,2]")
    if labels.dtype != torch.long or valid.dtype != torch.bool:
        raise ValueError("Qsafe labels must be int64 and mask must be bool")
    if ((labels < -1) | (labels > 2)).any() or ((labels >= 0) != valid).any():
        raise ValueError("Qsafe risk IDs must be -1/0/1/2 and agree with the valid mask")
    return labels, valid


def phase_loss_values(class_loss_sum, class_denominator, *, loss_mode=DEFAULT_QSAFE_LOSS_MODE):
    """Step objective from additive class statistics; positive fractional counts are exact.

    Training uses global counts / (DP size * microbatches), compensating both
    gradient averaging and outer microbatch division. Absent classes stay zero.
    """
    validate_phase_loss_config(loss_mode)
    if loss_mode == "raw":
        return class_loss_sum.sum() / class_denominator.sum().clamp_min(1e-12)
    present = (class_denominator > 0).to(class_loss_sum.dtype)
    means = class_loss_sum / class_denominator.clamp_min(1e-12)
    return (means * present).sum() / present.sum().clamp_min(1)


def phase_loss(logits, labels, valid, *, class_denominator=None, loss_mode=DEFAULT_QSAFE_LOSS_MODE):
    """Return masked CE and additive detached statistics. All-null loss is connected zero."""
    labels, valid = phase_target_labels(labels, valid)
    if logits.ndim != 3 or logits.shape[1:] != (2, 3) or labels.shape != logits.shape[:2]:
        raise ValueError("Qsafe expects logits[B,2,3], labels/mask[B,2]")
    labels, valid = labels.to(logits.device), valid.to(logits.device)
    per_arm = F.cross_entropy(
        logits.float().reshape(-1, 3), labels.reshape(-1), ignore_index=-1, reduction="none"
    ).reshape_as(labels)
    safe_labels = labels.clamp_min(0)
    one_hot = F.one_hot(safe_labels, 3).to(per_arm.dtype) * valid[..., None]
    class_loss_sum = (per_arm[..., None] * one_hot).sum((0, 1))
    class_valid_count = one_hot.sum((0, 1))
    divisor = class_valid_count if class_denominator is None else class_denominator.to(per_arm)
    if divisor.shape != (3,) or not torch.isfinite(divisor).all() or (divisor < 0).any():
        raise ValueError("Qsafe class_denominator must be finite, nonnegative, shape [3]")
    loss = phase_loss_values(class_loss_sum, divisor, loss_mode=loss_mode)
    bins = safe_labels * 3 + logits.detach().argmax(-1)
    confusion = (F.one_hot(bins, 9) * valid[..., None]).sum(0).reshape(2, 3, 3)
    metrics = {
        "arm_phase/valid_count": valid.sum().float().detach(),
        "arm_phase/unknown_count": (~valid).sum().float().detach(),
        "arm_phase/total_count": per_arm.new_tensor(valid.numel()),
        "arm_phase/confusion": confusion.detach(),
        "arm_phase/class_loss_sum": class_loss_sum.detach(),
        "arm_phase/class_valid_count": class_valid_count.detach(),
        "arm_phase/loss_used": loss.detach(),
    }
    return loss, metrics


def phase_microbatch_class_count(micro_batches):
    """Local support over one optimizer step; every DP rank must all-reduce, even zero."""
    counts = torch.zeros(3, dtype=torch.long)
    for batch in micro_batches:
        labels, valid = phase_target_labels(batch.get("arm_phase_labels"), batch.get("arm_phase_valid_mask"))
        counts += torch.bincount(labels[valid], minlength=3).cpu()
    return counts


def masked_action_loss(losses, joint_mask=None, action_is_pad=None, action_dim=None):
    if joint_mask is None:
        losses = losses[..., :action_dim]
        mask = torch.ones_like(losses, dtype=torch.bool)
    else:
        if joint_mask.shape != losses.shape:
            raise ValueError("joint_mask must match action loss shape")
        mask = joint_mask.bool()
    if action_is_pad is not None:
        if action_is_pad.shape != losses.shape[:2]:
            raise ValueError("action_is_pad must have shape [B,H]")
        mask = mask & ~action_is_pad.bool().unsqueeze(-1)
    masked = losses * mask
    return masked.sum() / mask.sum().clamp_min(1), masked.sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
