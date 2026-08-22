import torch

from train.core.losses import CFGOPDConfig
from train.trainers.verl_loss import CFGOPDVERLLoss


def test_verl_loss_bridge_produces_token_losses_then_scalar():
    bridge = CFGOPDVERLLoss(CFGOPDConfig(entropy_quantile=1.0, top_k_logits=None))
    student = torch.zeros(1, 2, 3, requires_grad=True)
    data = {
        "teacher_logits_pos": torch.zeros_like(student),
        "teacher_logits_neg": torch.ones_like(student),
        "is_correct": torch.tensor([False]),
        "response_mask": torch.ones(1, 2),
    }
    output = bridge(student_logits=student, data=data)
    assert output["distillation_losses"].shape == (1, 2)
    loss, metrics = bridge(model_output=output, data=data)
    assert loss.ndim == 0
    assert "cfg_trigger_ratio" in metrics
