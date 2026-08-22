import torch

from train.trainers.cfg_opd_distillation import _response_flat_mask


def test_response_mask_selects_logits_that_predict_response_tokens():
    # Sequence layout: [p0, p1, p2, r0, r1].  Next-token logits at p2 and r0
    # predict r0 and r1 respectively; VERL's no_padding_2_padding selects these
    # same positions during final loss reduction.
    input_ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor([10, 11, 12, 13, 14]), offsets=torch.tensor([0, 5])
    )
    active, rows = _response_flat_mask(
        {
            "input_ids": input_ids,
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "response_mask": torch.ones(1, 2, dtype=torch.long),
        },
        total_tokens=5,
        device=torch.device("cpu"),
    )
    assert torch.equal(active, torch.tensor([False, False, True, True, False]))
    assert torch.equal(rows, torch.zeros(5, dtype=torch.long))
