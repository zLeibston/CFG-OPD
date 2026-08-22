import json

from train.core.metrics import ExperimentTracker
from train.trainers.verl_driver import install_cfg_opd_loss


def test_tracker_persists_metrics_to_jsonl_without_wandb(tmp_path):
    tracker = ExperimentTracker(output_dir=tmp_path, project="cfg-opd", run_name="unit", wandb_mode="disabled")
    tracker.log({"train/loss": 1.25, "cfg_trigger_ratio": 0.5}, step=3)
    tracker.finish()
    row = json.loads((tmp_path / "metrics.jsonl").read_text().strip())
    assert row == {"cfg_trigger_ratio": 0.5, "step": 3, "train/loss": 1.25}


def test_verl_driver_installs_adapter_loss_closure():
    class Worker:
        def set_loss_fn(self, loss_fn):
            self.loss_fn = loss_fn
    class Adapter:
        def verl_loss_fn(self):
            return "closure"
    worker = Worker()
    install_cfg_opd_loss(worker, Adapter())
    assert worker.loss_fn == "closure"
