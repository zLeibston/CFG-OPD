import torch

from train.core.losses import CFGOPDConfig
from train.trainers.actor_logits import CFGOPDActorLogitsProcessor


def test_actor_processor_emits_verl_cfg_fields():
    processor = CFGOPDActorLogitsProcessor(CFGOPDConfig(entropy_quantile=1.0, top_k_logits=None))
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    fields = processor(
        student_logits=logits,
        teacher_logits_pos=torch.zeros_like(logits),
        teacher_logits_neg=torch.ones_like(logits),
        is_correct=torch.tensor([False]),
        response_mask=torch.ones(1, 2),
    )
    assert fields["cfg_opd_losses"].shape == (1, 2)
    assert fields["student_entropy"].shape == (1, 2)
    assert fields["cfg_trigger_ratio"].ndim == 0
