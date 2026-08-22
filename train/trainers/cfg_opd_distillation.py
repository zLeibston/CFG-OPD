"""Native VERL registration for memory-safe dual-teacher CFG-OPD.

VERL teacher servers return top-k log-probabilities, not full vocabulary
logits.  CFG-OPD therefore retains the positive teacher's *entire* probability
mass by representing its unreported vocabulary as one tail bucket.  CFG only
changes positive-teacher top-k tokens; the tail remains the positive target.
The resulting reverse-KL is the exact KL of this top-k-plus-tail partition,
rather than the previous, incorrectly re-normalized top-k-only objective.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from verl.trainer.distillation.losses import DistillationLossSettings, register_distillation_loss
from verl.workers.utils.padding import no_padding_2_padding
from train.trainers.cfg_opd_agent import install_cfg_opd_agent_hooks


def _values(value: torch.Tensor) -> torch.Tensor:
    return value.values() if value.is_nested else value.flatten(0, 1)


def _response_flat_mask(data, total_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Map response *prediction* positions onto packed, next-token logits.

    VERL stores the teacher distribution at position ``t`` for the token at
    ``t + 1`` and later applies the same one-token shift in
    ``no_padding_2_padding``.  The first response token is consequently
    predicted at the final prompt position, not at its own sequence index.
    """
    offsets = data["input_ids"].offsets().to(device)
    lengths = offsets.diff()
    batch = lengths.numel()
    response_width = data["response_mask"].shape[1]
    response_lengths = data["attention_mask"][:, -response_width:].sum(dim=1).to(device)
    prompt_lengths = lengths - response_lengths
    rows = torch.repeat_interleave(torch.arange(batch, device=device), lengths)
    local = torch.arange(total_tokens, device=device) - offsets[:-1].repeat_interleave(lengths)
    response_local = local - prompt_lengths[rows] + 1
    in_response = (response_local >= 0) & (response_local < response_lengths[rows])
    safe_local = response_local.clamp(0, max(response_width - 1, 0))
    active = torch.zeros(total_tokens, device=device, dtype=torch.bool)
    active[in_response] = data["response_mask"].to(device=device, dtype=torch.bool)[rows[in_response], safe_local[in_response]]
    return active, rows


def _sparse_cfg_topk_loss(config, distillation_config, data, student_logits, data_format: str = "thd"):
    """Return the top-k-plus-tail reverse-KL fields consumed by VERL.

    The selected vocabulary is exactly the positive teacher's top-k, matching
    ``top_k_logits`` in the algorithm specification.  The unselected positive
    teacher probability and student probability are each retained in a tail
    bucket, so correct trajectories preserve the positive teacher target
    instead of silently renormalizing it onto top-k tokens.
    """
    del data_format
    if student_logits.shape[0] != 1:
        raise ValueError("CFG-OPD packed FSDP path expects leading batch size one")
    required = ("teacher_pos_ids", "teacher_pos_logprobs", "teacher_neg_ids", "teacher_neg_logprobs", "cfg_mti_mask")
    if any(key not in data.keys() for key in required):
        raise RuntimeError("dual teacher fields were not transported from the CFG-OPD agent loop")

    logits = student_logits.squeeze(0)
    pos_ids, pos_lp = (_values(data["teacher_pos_ids"]).to(logits.device), _values(data["teacher_pos_logprobs"]).to(logits.device))
    neg_ids, neg_lp = (_values(data["teacher_neg_ids"]).to(logits.device), _values(data["teacher_neg_logprobs"]).to(logits.device))
    mti_mask = _values(data["cfg_mti_mask"]).to(logits.device, dtype=torch.bool)
    if pos_ids.shape[0] != logits.shape[0] or neg_ids.shape[0] != logits.shape[0]:
        raise RuntimeError("teacher trace and packed student logits have different sequence lengths")

    raw_candidates = pos_ids.long()
    in_student_vocab = (raw_candidates >= 0) & (raw_candidates < logits.shape[-1])
    # Never clamp teacher-only vocabulary ids onto the student's final token.
    # They remain part of the positive teacher tail bucket below.
    candidates = raw_candidates.clamp(0, logits.shape[-1] - 1)
    student_logp = F.log_softmax(logits.float(), dim=-1)
    student_probs = student_logp.exp().gather(-1, candidates)
    pos_probs = pos_lp.float().exp()

    # vLLM normally returns unique top-k ids.  The mask also makes this safe
    # for an implementation that happens to return duplicate ids.
    duplicate = raw_candidates.unsqueeze(-1).eq(raw_candidates.unsqueeze(-2)).tril(diagonal=-1).any(dim=-1)
    selected = ~duplicate & in_student_vocab
    student_probs = student_probs * selected
    pos_probs = pos_probs * selected

    # Match each positive top-k id with the negative trace.  A missing negative
    # token means that its logit delta cannot be recovered, so that selected
    # token keeps the positive teacher target (delta = 0), never a fabricated
    # large guidance signal.
    matches = raw_candidates.unsqueeze(-1).eq(neg_ids.long().unsqueeze(-2))
    has_negative = matches.any(dim=-1)
    neg_for_pos = torch.where(matches, neg_lp.float().unsqueeze(-2), torch.finfo(torch.float32).min).amax(dim=-1)

    response, rows = _response_flat_mask(data, logits.shape[0], logits.device)
    entropy = -(F.softmax(logits.float(), dim=-1) * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
    if mti_mask.shape[0] != logits.shape[0]:
        raise RuntimeError("CFG-OPD MTI mask and packed student logits have different sequence lengths")
    # The reward function returns binary correctness.  Scores are attached to
    # the final response token by VERL's agent loop.
    scores = data.get("rm_scores", None)
    if scores is None:
        raise RuntimeError("CFG-OPD requires rm_scores from data.cfg_opd_reward.compute_score")
    correct = scores.to(logits.device).amax(dim=1).gt(0.5)
    cfg_mask = response & mti_mask & ~correct[rows]

    gamma = float(distillation_config.distillation_loss.cfg_gamma)
    delta = torch.where(has_negative & selected, pos_lp.float() - neg_for_pos, torch.zeros_like(pos_lp.float()))
    # Log-probability differences equal logit differences up to a constant.
    # On the restricted guidance support this is the observable, stable CFG
    # signal supplied by vLLM.  The tail's positive-teacher mass is unchanged.
    guided_probs = pos_probs * torch.exp(cfg_mask[:, None].float() * gamma * delta)
    teacher_tail = (1.0 - pos_probs.sum(dim=-1)).clamp_min(torch.finfo(torch.float32).eps)
    normalizer = (guided_probs.sum(dim=-1) + teacher_tail).clamp_min(torch.finfo(torch.float32).eps)
    target_probs = guided_probs / normalizer[:, None]
    target_tail = teacher_tail / normalizer

    student_tail = (1.0 - student_probs.sum(dim=-1)).clamp_min(torch.finfo(torch.float32).eps)
    token_kl = student_probs * (student_probs.clamp_min(torch.finfo(torch.float32).eps).log() - target_probs.clamp_min(torch.finfo(torch.float32).eps).log())
    tail_kl = student_tail * (student_tail.log() - target_tail.clamp_min(torch.finfo(torch.float32).eps).log())
    losses = token_kl.sum(dim=-1) + tail_kl
    losses = losses * response.to(losses.dtype)
    zeros = torch.zeros_like(losses)
    return {
        "distillation_losses": losses.unsqueeze(0),
        "student_mass": zeros.unsqueeze(0),
        "teacher_mass": zeros.unsqueeze(0),
        "cfg_trigger": cfg_mask.to(losses.dtype).unsqueeze(0),
        "cfg_entropy": entropy.detach().unsqueeze(0),
    }


@register_distillation_loss(DistillationLossSettings(names=["cfg_opd"], use_topk=True))
def cfg_opd_distillation_loss(config, distillation_config, model_output, data):
    losses = no_padding_2_padding(model_output["distillation_losses"], data)
    response_mask = data["response_mask"].bool()
    trigger = no_padding_2_padding(model_output["cfg_trigger"], data)
    entropy = no_padding_2_padding(model_output["cfg_entropy"], data)
    valid = response_mask
    metrics: dict[str, Any] = {
        "cfg_opd/cfg_trigger_ratio": trigger[valid].mean() if valid.any() else trigger.new_zeros(()),
        "cfg_opd/avg_student_entropy": entropy[valid].mean() if valid.any() else entropy.new_zeros(()),
        "cfg_opd/avg_kl_divergence": losses[valid].mean() if valid.any() else losses.new_zeros(()),
    }
    return losses, metrics


def install_verl_cfg_opd_extension() -> None:
    """Install CFG's logit processor into VERL without forking its trainer."""
    import verl.trainer.distillation.losses as verl_losses

    install_cfg_opd_agent_hooks()

    original = verl_losses.compute_topk_loss
    if getattr(original, "_cfg_opd_wrapped", False):
        return

    def dispatch(config, distillation_config, data, student_logits, data_format):
        if distillation_config.distillation_loss.loss_mode == "cfg_opd":
            return _sparse_cfg_topk_loss(config, distillation_config, data, student_logits, data_format)
        return original(config, distillation_config, data, student_logits, data_format)

    dispatch._cfg_opd_wrapped = True
    verl_losses.compute_topk_loss = dispatch

    # VERL's V1 trainer normally computes PPO advantages even when the actor
    # loss is pure supervised distillation.  CFG-OPD deliberately disables
    # task-reward and policy-gradient terms, so avoid loading a critic solely
    # to create tensors that the loss never reads.  Zero placeholders retain
    # VERL's standard metrics schema and TransferQueue lifecycle.
    from tensordict import TensorDict
    import verl.trainer.ppo.v1.trainer_base as trainer_base

    original_advantage = trainer_base.PPOTrainer._compute_advantage
    if not getattr(original_advantage, "_cfg_opd_wrapped", False):
        def cfg_opd_advantage(self, batch, metrics):
            loss_config = self.distillation_config.distillation_loss if self.distillation_config is not None else None
            direct_distillation = loss_config is not None and not loss_config.use_task_rewards and not loss_config.use_policy_gradient
            if not direct_distillation:
                return original_advantage(self, batch, metrics)
            data = trainer_base.tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"]
            )
            zeros = torch.zeros_like(data["response_mask"], dtype=torch.float32)
            trainer_base.tq.kv_batch_put(
                keys=batch.keys,
                partition_id=batch.partition_id,
                fields=TensorDict({"values": zeros, "advantages": zeros, "returns": zeros}, batch_size=len(batch)),
            )
            return batch

        cfg_opd_advantage._cfg_opd_wrapped = True
        trainer_base.PPOTrainer._compute_advantage = cfg_opd_advantage


install_verl_cfg_opd_extension()
