"""Actor-side full-logit processor used by the CFG-OPD VERL worker."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.core.losses import CFGOPDConfig, compute_cfg_opd_token_loss


class CFGOPDActorLogitsProcessor:
    """Transform student and dual-teacher logits into VERL metric/loss fields."""

    def __init__(self, config: CFGOPDConfig) -> None:
        self.config = config

    def __call__(
        self,
        *,
        student_logits: torch.Tensor,
        teacher_logits_pos: torch.Tensor,
        teacher_logits_neg: torch.Tensor,
        is_correct: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses, metrics = compute_cfg_opd_token_loss(
            student_logits, teacher_logits_pos, teacher_logits_neg, is_correct, response_mask, self.config
        )
        vocab = min(student_logits.shape[-1], teacher_logits_pos.shape[-1], teacher_logits_neg.shape[-1])
        log_probs = F.log_softmax(student_logits[..., :vocab], dim=-1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        return {
            "cfg_opd_losses": losses,
            "distillation_losses": losses,
            "student_entropy": entropy.detach(),
            "cfg_trigger_ratio": metrics["cfg_trigger_ratio"],
        }
