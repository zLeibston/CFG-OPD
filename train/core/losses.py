"""Numerically stable, framework-independent CFG-OPD loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .cfg_steerer import entropy_gated_cfg_targets
from .metrics import masked_mean


@dataclass(frozen=True)
class CFGOPDConfig:
    """Algorithm-only hyperparameters, independent of a trainer framework."""

    gamma: float = 0.5
    entropy_quantile: float = 0.3
    top_k_logits: int | None = 100

    def __post_init__(self) -> None:
        if self.gamma < 0:
            raise ValueError("gamma must be non-negative")
        if not 0.0 < self.entropy_quantile <= 1.0:
            raise ValueError("entropy_quantile must be in (0, 1]")
        if self.top_k_logits is not None and self.top_k_logits <= 0:
            raise ValueError("top_k_logits must be positive or None")


def _validate_inputs(*tensors: torch.Tensor) -> None:
    student, positive, negative, correct, response = tensors
    if student.ndim != 3 or positive.ndim != 3 or negative.ndim != 3 or positive.shape[:2] != student.shape[:2] or negative.shape[:2] != student.shape[:2]:
        raise ValueError("student and teacher logits must share [B, T]")
    if correct.shape != (student.shape[0],):
        raise ValueError("is_correct must have shape [B]")
    if response.shape != student.shape[:2]:
        raise ValueError("response_mask must have shape [B, T]")


def compute_cfg_opd_loss(
    student_logits: torch.Tensor,
    teacher_logits_pos: torch.Tensor,
    teacher_logits_neg: torch.Tensor,
    is_correct: torch.Tensor,
    response_mask: torch.Tensor,
    config: CFGOPDConfig | None = None,
) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """Compute masked reverse-KL against entropy-gated CFG teacher targets.

    All logits retain gradients only through ``student_logits``. Teacher
    targets are detached so the teacher is never optimized by OPD loss.
    """
    config = config or CFGOPDConfig()
    _validate_inputs(student_logits, teacher_logits_pos, teacher_logits_neg, is_correct, response_mask)
    vocab = min(student_logits.shape[-1], teacher_logits_pos.shape[-1], teacher_logits_neg.shape[-1])
    student_logits, teacher_logits_pos, teacher_logits_neg = (x[..., :vocab] for x in (student_logits, teacher_logits_pos, teacher_logits_neg))
    response = response_mask.to(device=student_logits.device, dtype=torch.bool)
    steering = entropy_gated_cfg_targets(
        student_logits, teacher_logits_pos.detach(), teacher_logits_neg.detach(), is_correct, response,
        gamma=config.gamma, entropy_quantile=config.entropy_quantile, top_k_logits=config.top_k_logits,
    )
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    student_probs = student_log_probs.exp()
    teacher_log_probs = F.log_softmax(steering.target_logits, dim=-1)
    reverse_kl = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
    loss = masked_mean(reverse_kl, response)
    metrics = {
        "cfg_trigger_ratio": masked_mean(steering.cfg_mask.to(student_logits.dtype), response).detach(),
        "cfg_token_count": steering.cfg_mask.sum().detach(),
        "avg_student_entropy": masked_mean(steering.student_entropy, response).detach(),
        "avg_kl_divergence": loss.detach(),
        "response_token_count": response.sum().detach(),
    }
    return loss, metrics


def compute_cfg_opd_token_loss(
    student_logits: torch.Tensor, teacher_logits_pos: torch.Tensor, teacher_logits_neg: torch.Tensor,
    is_correct: torch.Tensor, response_mask: torch.Tensor, config: CFGOPDConfig | None = None,
) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """Return un-reduced [B,T] reverse-KL for VERL logits-processor hooks."""
    config = config or CFGOPDConfig()
    _validate_inputs(student_logits, teacher_logits_pos, teacher_logits_neg, is_correct, response_mask)
    vocab = min(student_logits.shape[-1], teacher_logits_pos.shape[-1], teacher_logits_neg.shape[-1])
    student_logits, teacher_logits_pos, teacher_logits_neg = (x[..., :vocab] for x in (student_logits, teacher_logits_pos, teacher_logits_neg))
    response = response_mask.to(device=student_logits.device, dtype=torch.bool)
    steering = entropy_gated_cfg_targets(student_logits, teacher_logits_pos.detach(), teacher_logits_neg.detach(), is_correct, response, gamma=config.gamma, entropy_quantile=config.entropy_quantile, top_k_logits=config.top_k_logits)
    log_s = F.log_softmax(student_logits, dim=-1)
    token_loss = (log_s.exp() * (log_s - F.log_softmax(steering.target_logits, dim=-1))).sum(dim=-1)
    return token_loss, {"cfg_trigger_ratio": masked_mean(steering.cfg_mask.to(token_loss.dtype), response).detach(), "avg_student_entropy": masked_mean(steering.student_entropy, response).detach()}
