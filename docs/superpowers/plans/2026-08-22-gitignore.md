# Git Ignore Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a root `.gitignore` that keeps CFG-OPD's source repository free of local models, data, experiment artifacts, and developer-specific files.

**Architecture:** A single root `.gitignore` uses directory rules for project-owned generated/downloaded content and extension/tool rules for generated artifacts that may appear elsewhere. No application code changes are needed. Validation will create no files and will inspect the ignore decisions through Git after repository initialization.

**Tech Stack:** Git ignore patterns, Bash, Git.

---

### Task 1: Define project and development artifact exclusions

**Files:**
- Create: `.gitignore`
- Test: Git ignore matching via `git check-ignore -v`

- [ ] **Step 1: Add the root ignore rules**

Write `.gitignore` with these sections and patterns:

```gitignore
# Local model weights and datasets
/models/
/data/

# Training, evaluation, checkpoint, and logging output
/results/
/outputs/
/wandb/
wandb/
*.tfevents.*
events.out.tfevents.*

# Checkpoints and exported model artifacts outside the project directories above
*.ckpt
*.pt
*.pth
*.bin
*.safetensors
*.onnx
*.adapter

# Python generated files and test/coverage output
__pycache__/
*.py[cod]
*.so
.pytest_cache/
.coverage
.coverage.*
htmlcov/

# Local environments, credentials, editor, and OS metadata
.env
.env.*
!.env.example
.venv/
venv/
env/
.idea/
.vscode/
.DS_Store
Thumbs.db
```

- [ ] **Step 2: Initialize Git if it has not been initialized**

Run: `git init`

Expected: output ending with `Initialized empty Git repository` (or another successful repository initialization message).

- [ ] **Step 3: Verify representative ignored paths**

Run: `git check-ignore -v models/DeepSeek-R1-Distill-Qwen-1.5B/model.safetensors data/processed/train.parquet outputs/2026-08-19/12-21-36/main_ppo.log`

Expected: each path is reported together with its matching `.gitignore` rule.

- [ ] **Step 4: Verify tracked source candidates remain visible**

Run: `git check-ignore train/configs/verl_cfg_opd.yaml scripts/train.sh README.md; test $? -eq 1`

Expected: no path is printed and the command exits successfully because none of the source/configuration files are ignored.

- [ ] **Step 5: Inspect the initial staging set before the first repository commit**

Run: `git status --short`

Expected: source, configuration, documentation, and setup files are candidates for staging; paths beneath `models/`, `data/`, `results/`, and `outputs/` are absent.
