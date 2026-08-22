"""CFG-OPD loss callback compatible with VERL FSDP logits-processor flow."""
from __future__ import annotations

from typing import Any
import torch
from train.core.losses import CFGOPDConfig, compute_cfg_opd_token_loss
from train.core.metrics import masked_mean


class CFGOPDVERLLoss:
    """Dual-signature callback: logits processing first, scalar reduction second."""
    def __init__(self, config: CFGOPDConfig):
        self.config = config
        self._metrics: dict[str, torch.Tensor] = {}

    def __call__(self, *, data: Any, student_logits: torch.Tensor | None = None, model_output: Any | None = None, dp_group=None):
        if student_logits is not None:
            losses, metrics = compute_cfg_opd_token_loss(student_logits, data["teacher_logits_pos"], data["teacher_logits_neg"], data["is_correct"], data["response_mask"], self.config)
            self._metrics = metrics
            return {"distillation_losses": losses}
        losses = model_output["distillation_losses"]
        loss = masked_mean(losses, data["response_mask"])
        return loss, {**self._metrics, "avg_kl_divergence": loss.detach()}
