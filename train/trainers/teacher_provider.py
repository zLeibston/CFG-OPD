"""Replaceable frozen-teacher logits providers for CFG-OPD."""
from __future__ import annotations
from typing import Mapping
import torch
from torch import nn

class LocalTeacherProvider:
    def __init__(self, model: nn.Module):
        self.model = model.eval()
        for p in model.parameters(): p.requires_grad_(False)
    def populate(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            out = {}
            for mode in ("pos", "neg"):
                ids = batch[f"teacher_input_ids_{mode}"]
                mask = batch.get(f"teacher_attention_mask_{mode}")
                result = self.model(input_ids=ids, attention_mask=mask)
                out[f"teacher_logits_{mode}"] = result.logits if hasattr(result, "logits") else result["logits"]
            return out
