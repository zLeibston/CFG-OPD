"""VERL V1 dataset adapter for the project's compact parquet schema."""
from __future__ import annotations

from typing import Any

from models.prompt_builder import PromptBuilder
from verl.utils.dataset.rl_dataset import RLHFDataset


class CFGOPDRLHFDataset(RLHFDataset):
    """Convert legacy string prompts into the chat messages required by V1.

    The stored parquet intentionally remains simple (``prompt`` is a string).
    VERL V1 AgentLoop requires a list of role/content dictionaries; without
    this conversion it treats the string as a character sequence and renders
    an empty Qwen conversation.
    """

    def _build_messages(self, example: dict[str, Any], key: str):
        prompt = example[key]
        if isinstance(prompt, str):
            return PromptBuilder().student_messages(prompt)
        return super()._build_messages(example, key)
