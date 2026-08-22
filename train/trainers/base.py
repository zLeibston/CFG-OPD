"""Trainer contracts and VERL batch adaptation, without importing verl."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn


@dataclass(frozen=True)
class TrainerStep:
    loss: torch.Tensor
    metrics: Mapping[str, torch.Tensor]


class OPDTrainerBase:
    """Framework-neutral OPD step that can be installed with VERL's set_loss_fn."""

    def __init__(self, student_model: nn.Module, teacher_model: nn.Module) -> None:
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        for parameter in self.teacher_model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _model_kwargs(batch: Mapping[str, Any], prefix: str = "") -> dict[str, torch.Tensor]:
        input_key = f"{prefix}input_ids"
        if input_key not in batch:
            raise KeyError(f"batch is missing required key: {input_key}")
        kwargs = {"input_ids": batch[input_key]}
        mask_key = f"{prefix}attention_mask"
        if mask_key in batch:
            kwargs["attention_mask"] = batch[mask_key]
        elif "attention_mask" in batch:
            kwargs["attention_mask"] = batch["attention_mask"]
        return kwargs

    @staticmethod
    def _logits(output: Any) -> torch.Tensor:
        return output.logits if hasattr(output, "logits") else output["logits"]

    def _teacher_logits(self, batch: Mapping[str, Any], prompt: str) -> torch.Tensor:
        direct_key = f"teacher_logits_{prompt}"
        if direct_key in batch:
            return batch[direct_key]
        with torch.no_grad():
            # Teacher prompts are named ``teacher_input_ids_pos`` rather than
            # the student's ``input_ids`` to keep parquet columns explicit.
            input_key = f"teacher_input_ids_{prompt}"
            if input_key not in batch:
                raise KeyError(f"batch needs {direct_key} or {input_key}")
            kwargs = {"input_ids": batch[input_key]}
            mask_key = f"teacher_attention_mask_{prompt}"
            if mask_key in batch:
                kwargs["attention_mask"] = batch[mask_key]
            elif "attention_mask" in batch:
                kwargs["attention_mask"] = batch["attention_mask"]
            return self._logits(self.teacher_model(**kwargs))

    def compute_loss(self, batch: Mapping[str, Any], model_output: Any | None = None) -> TrainerStep:
        raise NotImplementedError

    def verl_loss_fn(self):
        """Return the callable expected by modern VERL engine workers.

        VERL calls the closure as ``loss_fn(model_output, batch)`` after its
        distributed actor forward. This keeps algorithm code independent from
        VERL worker and backend internals.
        """
        def loss_fn(model_output: Any, batch: Mapping[str, Any]):
            step = self.compute_loss(batch, model_output=model_output)
            return step.loss, {key: value.detach() for key, value in step.metrics.items()}
        return loss_fn
