"""Standard positive-teacher OPD baseline using the same trainer contract."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from train.core.losses import CFGOPDConfig, compute_cfg_opd_loss
from .base import OPDTrainerBase, TrainerStep


class VanillaOPDTrainer(OPDTrainerBase):
    def __init__(self, student_model, teacher_model) -> None:
        super().__init__(student_model, teacher_model)

    def compute_loss(self, batch: Mapping[str, Any], model_output: Any | None = None) -> TrainerStep:
        student_output = model_output if model_output is not None else self.student_model(**self._model_kwargs(batch))
        positive = self._teacher_logits(batch, "pos")
        all_correct = torch.ones(positive.shape[0], dtype=torch.bool, device=positive.device)
        loss, metrics = compute_cfg_opd_loss(
            self._logits(student_output), positive, positive, all_correct, batch["response_mask"],
            CFGOPDConfig(),
        )
        return TrainerStep(loss=loss, metrics=metrics)
