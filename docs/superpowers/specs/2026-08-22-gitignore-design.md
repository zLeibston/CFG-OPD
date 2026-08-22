# Git Ignore Design

## Goal

Prepare CFG-OPD for publication as a source-only GitHub repository without
committing local model weights, downloaded/generated datasets, checkpoints,
evaluation outputs, experiment logs, credentials, or Python cache files.

## Scope

The root `.gitignore` will exclude:

- `models/` and `data/`, including all current local weights and datasets.
- `results/` and `outputs/`, which cover configured VERL checkpoints,
  exported LoRA adapters, evaluation JSON results, and Hydra logs.
- W&B directories, TensorBoard event files, generic checkpoint extensions,
  Python caches, test/coverage caches, local environment files, and common
  editor/OS metadata.

It will retain source code, YAML configuration, shell scripts, tests,
documentation, dependency manifests, and `third_party/verl/` so the repository
remains reproducible from its tracked setup materials.

## Verification

Check representative existing artifacts with `git check-ignore -v` after
initializing Git, and confirm that a source/configuration file is not ignored.
