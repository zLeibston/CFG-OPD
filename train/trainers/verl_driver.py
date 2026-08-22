"""Small, version-tolerant bridge from CFG-OPD adapters to VERL workers."""

from __future__ import annotations

from typing import Protocol
from train.trainers.verl_loss import CFGOPDVERLLoss


class LossWorker(Protocol):
    def set_loss_fn(self, loss_fn): ...


def install_cfg_opd_loss(actor_worker: LossWorker, loss_adapter) -> None:
    """Install the framework-independent adapter on a VERL actor worker.

    ``TrainingWorker`` and distributed VERL actor worker groups expose this
    method in VERL 0.10. Keeping the bridge this small isolates API changes.
    """
    if not hasattr(actor_worker, "set_loss_fn"):
        raise TypeError("VERL actor worker must expose set_loss_fn(loss_fn)")
    actor_worker.set_loss_fn(loss_adapter.verl_loss_fn())


def install_cfg_opd_verl_loss(actor_worker: LossWorker, config) -> CFGOPDVERLLoss:
    """Install the VERL logits-processor callback; worker batches must carry teacher logits."""
    callback = CFGOPDVERLLoss(config)
    actor_worker.set_loss_fn(callback)
    return callback
