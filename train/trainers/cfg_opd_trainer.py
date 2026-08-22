"""CFG-OPD trainer adapter; core math remains in :mod:`train.core`."""

from __future__ import annotations

from typing import Any, Mapping

from train.core.losses import CFGOPDConfig, compute_cfg_opd_loss

from .base import OPDTrainerBase, TrainerStep


class CFGOPDTrainer(OPDTrainerBase):
    def __init__(self, student_model, teacher_model, config: CFGOPDConfig | None = None) -> None:
        super().__init__(student_model, teacher_model)
        self.config = config or CFGOPDConfig()

    def compute_loss(self, batch: Mapping[str, Any], model_output: Any | None = None) -> TrainerStep:
        student_output = model_output if model_output is not None else self.student_model(**self._model_kwargs(batch))
        loss, metrics = compute_cfg_opd_loss(
            self._logits(student_output), self._teacher_logits(batch, "pos"), self._teacher_logits(batch, "neg"),
            batch["is_correct"], batch["response_mask"], self.config,
        )
        return TrainerStep(loss=loss, metrics=metrics)
