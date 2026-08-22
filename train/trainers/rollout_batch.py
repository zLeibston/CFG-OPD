"""Build aligned student/dual-teacher batches from a single sampled response."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch

@dataclass(frozen=True)
class Rollout:
    problem: str
    response: str
    reference: str

class CFGOPDBatchBuilder:
    """Tokenizer boundary that guarantees teacher logits are response-aligned."""
    def __init__(self, tokenizer, prompt_builder, max_length: int):
        self.tokenizer, self.prompts, self.max_length = tokenizer, prompt_builder, max_length

    def build(self, rollouts: Sequence[Rollout]):
        del rollouts
        raise RuntimeError(
            "CFGOPDBatchBuilder uses an obsolete full-prompt negative branch. "
            "Use scripts/train.sh and the native VERL CFG-OPD agent loop, which "
            "constructs c + y_<t> + OUTPUT ERROR per selected token prefix."
        )
