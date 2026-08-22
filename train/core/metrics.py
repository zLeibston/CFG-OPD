"""Small helpers for detached, distributed-friendly training metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over selected values, returning zero for an empty mask."""
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


class ExperimentTracker:
    """Persist metrics locally and optionally mirror them to Weights & Biases."""

    def __init__(self, output_dir: str | Path, project: str, run_name: str, wandb_mode: str = "disabled") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_file = (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._wandb_run = None
        if wandb_mode != "disabled":
            try:
                import wandb
                self._wandb_run = wandb.init(project=project, name=run_name, dir=str(self.output_dir), mode=wandb_mode)
            except ImportError as exc:
                raise RuntimeError("wandb_mode is enabled but wandb is not installed") from exc

    @staticmethod
    def _scalar(value: object) -> float | int | str | bool:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if isinstance(value, (float, int, str, bool)):
            return value
        raise TypeError(f"Metric values must be scalar, got {type(value).__name__}")

    def log(self, metrics: Mapping[str, object], step: int) -> None:
        row = {key: self._scalar(value) for key, value in metrics.items()}
        row["step"] = int(step)
        self._metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
        self._metrics_file.flush()
        if self._wandb_run is not None:
            self._wandb_run.log(row, step=step)

    def finish(self) -> None:
        if not self._metrics_file.closed:
            self._metrics_file.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
