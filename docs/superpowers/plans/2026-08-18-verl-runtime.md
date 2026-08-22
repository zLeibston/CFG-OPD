# VERL Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a replaceable CFG-OPD runtime with dataset preparation, checkpointing, local/W&B logging, and VERL worker integration.

**Architecture:** Runtime concerns live outside the tensor-loss core. A tracker fan-outs scalar metrics to JSONL and optional W&B; checkpoint and rollout interfaces are protocols, so VERL worker versions or rollout engines can change independently.

**Tech Stack:** PyTorch, VERL, vLLM, Ray, W&B, datasets, PyYAML, pytest.

---

### Task 1: Tracking and checkpoints

**Files:** `train/core/metrics.py`, `tests/test_runtime.py`

- [ ] Write a failing test for JSONL metric persistence and disabled/offline W&B operation.
- [ ] Implement a framework-neutral tracker and checkpoint manifest writer.
- [ ] Run `pytest tests/test_runtime.py -q`.

### Task 2: VERL hooks and CLI lifecycle

**Files:** `train/trainers/verl_driver.py`, `train/run_train.py`, `train/configs/cfg_opd.yaml`, `scripts/train.sh`

- [ ] Write failing tests for driver configuration and loss hook registration against a fake VERL worker.
- [ ] Implement the worker-facing loss hook and lifecycle configuration validation.
- [ ] Run relevant tests.

### Task 3: Data preparation contract

**Files:** `data/prepare_cfg_opd.py`, `scripts/prepare_data.sh`, `tests/test_prepare_data.py`

- [ ] Write a failing test converting source prompt/solution records into parquet-ready rows.
- [ ] Implement the prepared dataset schema and deterministic train/validation split.
- [ ] Run the complete project test suite.
