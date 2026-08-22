import torch
from torch import nn

from train.core.losses import CFGOPDConfig
from train.trainers.cfg_opd_trainer import CFGOPDTrainer
from train.trainers.vanilla_opd_trainer import VanillaOPDTrainer


class TinyCausalLM(nn.Module):
    def __init__(self, bias: float):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(bias))

    def forward(self, input_ids, attention_mask=None):
        vocab = 4
        logits = torch.nn.functional.one_hot(input_ids % vocab, vocab).float() + self.bias
        return type("Output", (), {"logits": logits})()


def _batch():
    return {
        "input_ids": torch.tensor([[0, 1, 2]]),
        "response_mask": torch.tensor([[0, 1, 1]]),
        "is_correct": torch.tensor([False]),
        "teacher_input_ids_pos": torch.tensor([[1, 1, 1]]),
        "teacher_input_ids_neg": torch.tensor([[2, 2, 2]]),
    }


def test_cfg_trainer_adapts_verl_shaped_batch_to_core_loss():
    trainer = CFGOPDTrainer(
        student_model=TinyCausalLM(0.0), teacher_model=TinyCausalLM(0.0),
        config=CFGOPDConfig(entropy_quantile=1.0, top_k_logits=None),
    )
    result = trainer.compute_loss(_batch())
    assert result.loss.ndim == 0
    assert result.metrics["cfg_token_count"].item() == 2


def test_vanilla_opd_ignores_negative_prompt_and_outcome():
    trainer = VanillaOPDTrainer(student_model=TinyCausalLM(0.0), teacher_model=TinyCausalLM(0.0))
    batch = _batch()
    first = trainer.compute_loss(batch).loss
    batch["teacher_input_ids_neg"] = torch.tensor([[3, 3, 3]])
    batch["is_correct"] = torch.tensor([True])
    second = trainer.compute_loss(batch).loss
    assert torch.allclose(first, second)
