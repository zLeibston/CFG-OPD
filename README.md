# CFG-OPD

Classifier-Free Guidance On-Policy Distillation (CFG-OPD) for mathematical LLM post-training.

## Layout

- `train/core`: pure PyTorch entropy-gated CFG and reverse-KL; no VERL imports.
- `train/trainers`: replaceable CFG-OPD and vanilla OPD adapters. Each exposes `verl_loss_fn()` for a modern VERL `TrainingWorker.set_loss_fn` call.
- `data/verifier.py`: answer-equivalence checker shared by rollouts and evaluation.
- `eval`: local JSONL/parquet benchmark adapters and generator.

## Environment

Use Python 3.10 or 3.11 and a CUDA-compatible PyTorch build. First install PyTorch for the target CUDA version, then:

```bash
python -m pip install -r requirements.txt
```

VERL, Ray and vLLM must be installed as a mutually compatible set for the cluster CUDA driver. Verify the selected version provides `verl.workers.engine_workers.TrainingWorker.set_loss_fn`; this project deliberately relies on that hook rather than subclassing a version-specific RayPPOTrainer. Configure LoRA with FSDP/FSDP2 and vLLM/SGLang through the pinned VERL environment.

## Training

The project contains a native VERL entrypoint: the actor/rollout pool uses six
L40S GPUs and two vLLM replicas of one frozen teacher use one GPU each.  The
custom agent loop obtains a normal teacher trace, then—only for wrong,
high-entropy response positions—queries the MTI-style prefix
`c + y_<t> + OUTPUT ERROR`.  A stable cache session pins all teacher requests
from one trajectory to the same vLLM replica, allowing native prefix-KV reuse.
The actor callback computes entropy-gated reverse-KL on the sparse top-k+tail
partition. VERL owns vLLM weight synchronization, checkpoints and W&B logging.

```bash
conda activate aig
bash scripts/prepare_data.sh
bash scripts/train.sh
```

Useful overrides are standard Hydra overrides, for example:

```bash
bash scripts/train.sh trainer.experiment_name=debug trainer.total_training_steps=2 trainer.logger='[console]'
```

Checkpoint output is `results/train/cfg_opd/checkpoints`; W&B uses the project
and run names in `train/configs/verl_cfg_opd.yaml`.  `train/core` remains
framework independent, and the legacy `CFGOPDTrainer`/`VanillaOPDTrainer`
adapters can still be selected by external trainers without changing the core
algorithm.

## Tests

```bash
pytest -q
python main.py --help
```
