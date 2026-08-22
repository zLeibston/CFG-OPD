"""CFG-OPD launch support for a custom VERL driver."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import yaml

from train.core.losses import CFGOPDConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"algorithm", "student_model", "teacher_model", "train_file", "cfg_opd", "verl"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"training config is missing: {sorted(missing)}")
    CFGOPDConfig(**config["cfg_opd"])
    return config


def build_loss_adapter(config: dict[str, Any], student_model, teacher_model):
    from train.trainers.cfg_opd_trainer import CFGOPDTrainer
    from train.trainers.vanilla_opd_trainer import VanillaOPDTrainer

    if config["algorithm"] == "cfg_opd":
        return CFGOPDTrainer(student_model, teacher_model, CFGOPDConfig(**config["cfg_opd"]))
    if config["algorithm"] == "vanilla_opd":
        return VanillaOPDTrainer(student_model, teacher_model)
    raise ValueError("algorithm must be cfg_opd or vanilla_opd")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch CFG-OPD through a project-specific VERL driver.")
    parser.add_argument("--config", default="train/configs/cfg_opd.yaml")
    parser.add_argument("--verl-driver", required=True, help="module:function; called as driver(config, loss_adapter)")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        import verl  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("VERL is required. Install the pinned environment from README.md.") from exc
    from models.model_loader import LoRAConfig, load_causal_lm

    student, _ = load_causal_lm(config["student_model"], lora=LoRAConfig(**config["lora"]))
    teacher, _ = load_causal_lm(config["teacher_model"], device_map="auto")
    module, function = args.verl_driver.split(":", 1)
    driver = getattr(importlib.import_module(module), function)
    driver(config, build_loss_adapter(config, student, teacher))


if __name__ == "__main__":
    main()
