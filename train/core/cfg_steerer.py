"""Entropy-gated classifier-free guidance for OPD targets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SteeringResult:
    """Teacher targets and the response-token locations where CFG was applied."""

    target_logits: torch.Tensor
    cfg_mask: torch.Tensor
    student_entropy: torch.Tensor


def entropy_gated_cfg_targets(
    student_logits: torch.Tensor,
    teacher_logits_pos: torch.Tensor,
    teacher_logits_neg: torch.Tensor,
    is_correct: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    gamma: float,
    entropy_quantile: float,
    top_k_logits: int | None,
) -> SteeringResult:
    """Construct per-token teacher targets without loops over batch or time.

    The top ``entropy_quantile`` fraction is computed independently for each
    sequence after padding is excluded.  Correct rollouts always retain the
    positive teacher distribution.
    """
    response = response_mask.to(device=student_logits.device, dtype=torch.bool)
    log_probs = F.log_softmax(student_logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)

    # Padding receives -inf, and a per-row quantile gives a sequence-local
    # threshold. Empty response rows are explicitly disabled below.
    eligible_entropy = entropy.masked_fill(~response, float("-inf"))
    sorted_entropy, _ = eligible_entropy.sort(dim=-1, descending=True)
    valid_count = response.sum(dim=-1)
    rank = torch.ceil(valid_count.to(torch.float32) * entropy_quantile).to(torch.long)
    rank = (rank - 1).clamp_min(0)
    threshold = sorted_entropy.gather(1, rank.unsqueeze(1)).squeeze(1)
    high_entropy = response & (entropy >= threshold.unsqueeze(1)) & (valid_count.unsqueeze(1) > 0)
    invalid = ~is_correct.to(device=student_logits.device, dtype=torch.bool)
    cfg_mask = high_entropy & invalid.unsqueeze(1)

    delta = teacher_logits_pos - teacher_logits_neg
    if top_k_logits is not None and top_k_logits < delta.shape[-1]:
        indices = teacher_logits_pos.topk(top_k_logits, dim=-1).indices
        limited_delta = torch.zeros_like(delta)
        limited_delta.scatter_(-1, indices, delta.gather(-1, indices))
        delta = limited_delta

    target_logits = torch.where(
        cfg_mask.unsqueeze(-1), teacher_logits_pos + float(gamma) * delta, teacher_logits_pos
    )
    return SteeringResult(target_logits=target_logits, cfg_mask=cfg_mask, student_entropy=entropy)
