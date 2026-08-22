import pytest
import torch

from train.core.losses import CFGOPDConfig, compute_cfg_opd_loss
from train.core.cfg_steerer import entropy_gated_cfg_targets


def _logits(rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_correct_examples_use_positive_teacher_reverse_kl_only():
    student = _logits([[[2.0, 0.0], [0.0, 2.0]]])
    positive = _logits([[[0.0, 2.0], [2.0, 0.0]]])
    negative = _logits([[[20.0, -20.0], [-20.0, 20.0]]])
    loss, metrics = compute_cfg_opd_loss(
        student, positive, negative, torch.tensor([True]), torch.ones(1, 2),
        CFGOPDConfig(gamma=99.0, entropy_quantile=0.5),
    )
    expected = (torch.softmax(student, -1) * (
        torch.log_softmax(student, -1) - torch.log_softmax(positive, -1)
    )).sum(-1).mean()
    assert torch.allclose(loss, expected)
    assert metrics["cfg_trigger_ratio"].item() == 0.0


def test_invalid_example_guides_only_its_high_entropy_valid_tokens():
    student = _logits([[[0.0, 0.0], [8.0, -8.0], [0.0, 0.0]]])
    positive = torch.zeros_like(student)
    negative = _logits([[[0.0, 3.0], [0.0, 3.0], [0.0, 3.0]]])
    _, metrics = compute_cfg_opd_loss(
        student, positive, negative, torch.tensor([False]), torch.tensor([[1, 1, 0]]),
        CFGOPDConfig(gamma=1.0, entropy_quantile=0.5),
    )
    assert metrics["cfg_trigger_ratio"].item() == pytest.approx(0.5)
    assert metrics["cfg_token_count"].item() == 1


def test_top_k_restricts_guidance_delta_to_positive_teacher_candidates():
    student = _logits([[[0.0, 0.0, 0.0]]])
    positive = _logits([[[10.0, 2.0, 1.0]]])
    negative = _logits([[[0.0, -10.0, -10.0]]])
    result = entropy_gated_cfg_targets(
        student, positive, negative, torch.tensor([False]), torch.ones(1, 1),
        gamma=1.0, entropy_quantile=1.0, top_k_logits=1,
    )
    # Only the positive teacher's most likely token receives its delta.
    assert torch.equal(result.target_logits, _logits([[[20.0, 2.0, 1.0]]]))


@pytest.mark.parametrize("quantile", [0.0, 1.1])
def test_invalid_quantile_is_rejected(quantile):
    with pytest.raises(ValueError, match="entropy_quantile"):
        CFGOPDConfig(entropy_quantile=quantile)


def test_logits_with_padded_teacher_vocab_are_aligned_to_common_vocab():
    student = torch.zeros(1, 1, 3)
    teacher = torch.zeros(1, 1, 5)
    loss, _ = compute_cfg_opd_loss(student, teacher, teacher, torch.tensor([True]), torch.ones(1, 1))
    assert loss.ndim == 0
