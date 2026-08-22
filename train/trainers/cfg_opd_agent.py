"""Dual-teacher hooks for VERL agent-loop workers.

VERL V1 performs teacher tracing in ``AgentLoopWorker`` *after* the configured
agent loop returns.  Hooking that worker is therefore the smallest compatible
way to support CFG-OPD while preserving V1's TransferQueue, rollout and vLLM
weight-sync lifecycle.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from uuid import uuid4

import torch

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, AgentLoopWorker
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


_TRACE_FIELDS = (
    "teacher_pos_ids", "teacher_pos_logprobs", "teacher_neg_ids", "teacher_neg_logprobs", "cfg_mti_mask"
)


def _negative_instruction(worker) -> str:
    """Read the MTI-style negative cue from the resolved Hydra config."""
    prompts = worker.config.distillation.get("cfg_opd_prompts", {})
    if "negative" not in prompts:
        raise RuntimeError("CFG-OPD requires distillation.cfg_opd_prompts.negative")
    return str(prompts["negative"])


def _mti_settings(worker) -> tuple[int, int, str]:
    prompts = worker.config.distillation.get("cfg_opd_prompts", {})
    return (
        int(prompts.get("entropy_topk", 100)),
        int(prompts.get("negative_max_concurrency", 8)),
        str(prompts.get("cache_teacher_key", "positive")),
    )


async def _student_topk_entropy_trace(worker, sequence_ids, output, topk: int):
    """Return a top-k+tail entropy estimate for the current student policy."""
    traced = await worker.server_manager.generate(
        request_id=uuid4().hex,
        prompt_ids=sequence_ids,
        sampling_params={"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": topk},
        image_data=(output.multi_modal_data or {}).get("images"),
        video_data=(output.multi_modal_data or {}).get("videos"),
        audio_data=(output.multi_modal_data or {}).get("audios"),
        mm_processor_kwargs=output.mm_processor_kwargs,
    )
    logprobs = torch.tensor(traced.extra_fields["prompt_logprobs"], dtype=torch.float32)
    probs = logprobs.exp()
    tail = (1.0 - probs.sum(dim=-1)).clamp_min(torch.finfo(probs.dtype).eps)
    return -(probs * logprobs).sum(dim=-1) - tail * tail.log()


def _mti_response_mask(entropy: torch.Tensor, prompt_length: int, response_length: int, quantile: float) -> torch.Tensor:
    """Select top-q response prediction positions from a student entropy trace."""
    mask = torch.zeros_like(entropy, dtype=torch.bool)
    if response_length == 0:
        return mask
    positions = torch.arange(prompt_length - 1, prompt_length - 1 + response_length, device=entropy.device)
    count = max(1, int(torch.ceil(torch.tensor(response_length * quantile)).item()))
    selected = entropy[positions].topk(count).indices
    mask[positions[selected]] = True
    return mask


async def _compute_dual_teacher_logprobs(worker, output, prompt_ids, response_ids, validate, sample_kwargs=None):
    """Request and align both conditional teacher traces for one rollout."""
    if validate or not worker.distillation_enabled:
        return
    raw_messages = output.extra_fields.get("raw_prompt")
    if not isinstance(raw_messages, list) or not all(isinstance(message, dict) for message in raw_messages):
        raise RuntimeError("CFG-OPD requires chat-formatted raw_prompt messages from CFGOPDRLHFDataset")
    negative_instruction = _negative_instruction(worker)
    entropy_topk, negative_max_concurrency, cache_teacher_key = _mti_settings(worker)
    sequence_length = len(prompt_ids) + len(response_ids)
    # A stable key pins the normal trace and all MTI suffix probes from this
    # trajectory to one teacher replica.  vLLM then reuses the normal trace's
    # prefix KV blocks for ``c + y_<t> + cue`` without exposing unsafe private
    # block-manager handles to the agent loop.
    cache_session_id = f"cfg-opd-mti-{uuid4().hex}"

    async def trace_teacher(routing_key: str):
        """Trace the normal teacher distribution for the sampled sequence."""
        messages = deepcopy(raw_messages)
        rendered = worker.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            **worker.config.data.get("apply_chat_template_kwargs", {}),
        )
        # Hugging Face returns ``BatchEncoding`` for the local Qwen
        # tokenizers.  It is a Mapping but not a dict; iterating it yields
        # field names rather than token ids, which would make an invalid vLLM
        # request.
        condition_prompt_ids = rendered["input_ids"] if isinstance(rendered, Mapping) else rendered
        sequence_ids = list(condition_prompt_ids) + list(response_ids)
        if len(sequence_ids) < sequence_length:
            raise RuntimeError("conditioned teacher prompt unexpectedly shortened the student sequence")
        ids, logprobs = await worker.teacher_server_manager.compute_teacher_logprobs_single(
            sequence_ids=sequence_ids,
            multi_modal_data=output.multi_modal_data,
            mm_processor_kwargs=output.mm_processor_kwargs,
            routing_key=routing_key,
            request_id=cache_session_id,
        )
        # Prompt positions are masked out by the actor loss.  Cropping from the
        # right therefore preserves the response token traces exactly while
        # retaining VERL's required student-sequence tensor shape.
        return ids[-sequence_length:], logprobs[-sequence_length:]

    normal_messages = deepcopy(raw_messages)
    rendered = worker.tokenizer.apply_chat_template(
        normal_messages, tokenize=True, add_generation_prompt=True,
        **worker.config.data.get("apply_chat_template_kwargs", {}),
    )
    normal_prompt_ids = rendered["input_ids"] if isinstance(rendered, Mapping) else rendered

    # Correct trajectories need only the normal teacher target.  For errors,
    # first obtain the student entropy trace, then query only selected token
    # prefixes under ``c + y_<t + OUTPUT ERROR``.  This is the MTI negative
    # distribution; the cue is never inserted into the normal prompt.
    is_correct = output.reward_score is not None and float(output.reward_score) > 0.5
    if is_correct:
        positive_trace = await trace_teacher(cache_teacher_key)
        negative_trace = positive_trace
        mti_mask = torch.zeros(sequence_length, dtype=torch.bool)
    else:
        positive_trace, entropy = await asyncio.gather(
            trace_teacher(cache_teacher_key),
            _student_topk_entropy_trace(worker, list(prompt_ids) + list(response_ids), output, entropy_topk),
        )
        mti_mask = _mti_response_mask(
            entropy, len(prompt_ids), len(response_ids),
            float(worker.config.distillation.get("distillation_loss", {}).get("cfg_entropy_quantile", 0.3)),
        )
        positive_ids, positive_logprobs = positive_trace
        negative_ids, negative_logprobs = positive_ids.clone(), positive_logprobs.clone()
        cue_ids = worker.tokenizer.encode(negative_instruction, add_special_tokens=False)
        if not cue_ids:
            raise RuntimeError("CFG-OPD negative cue tokenized to an empty sequence")
        semaphore = asyncio.Semaphore(negative_max_concurrency)

        async def trace_suffix(response_index: int):
            # Appending y_t lets vLLM's prompt-logprob row at -2 represent the
            # distribution after the cue that predicts y_t; its final row is a
            # padding sentinel in VERL's extract_prompt_logprobs helper.
            request = list(normal_prompt_ids) + list(response_ids[:response_index]) + cue_ids + [response_ids[response_index]]
            async with semaphore:
                ids, logprobs = await worker.teacher_server_manager.compute_teacher_logprobs_single(
                    sequence_ids=request,
                    multi_modal_data=output.multi_modal_data,
                    mm_processor_kwargs=output.mm_processor_kwargs,
                    routing_key=cache_teacher_key,
                    request_id=cache_session_id,
                )
            return response_index, ids[-2], logprobs[-2]

        selected_response = (mti_mask.nonzero(as_tuple=False).flatten() - (len(prompt_ids) - 1)).tolist()
        suffixes = await asyncio.gather(*(trace_suffix(index) for index in selected_response))
        for response_index, ids, logprobs in suffixes:
            prediction_index = len(prompt_ids) - 1 + response_index
            negative_ids[prediction_index] = ids
            negative_logprobs[prediction_index] = logprobs
        negative_trace = (negative_ids, negative_logprobs)
    output.extra_fields.update(
        teacher_pos_ids=positive_trace[0],
        teacher_pos_logprobs=positive_trace[1],
        teacher_neg_ids=negative_trace[0],
        teacher_neg_logprobs=negative_trace[1],
        cfg_mti_mask=mti_mask,
    )


def install_cfg_opd_agent_hooks() -> None:
    """Patch only the two VERL extension points needed by V1 and V0 workers."""
    if getattr(AgentLoopWorker._compute_teacher_logprobs, "_cfg_opd_hook", False):
        return
    original_as_dict = AgentLoopOutput.as_dict

    async def dual_teacher_hook(self, output, prompt_ids, response_ids, validate, sample_kwargs=None):
        await _compute_dual_teacher_logprobs(self, output, prompt_ids, response_ids, validate, sample_kwargs)

    def dual_teacher_as_dict(self):
        # VERL's ``as_dict`` accesses ``extra_fields`` unconditionally but its
        # Pydantic default is omitted by ``exclude_unset`` for validation-only
        # outputs.  Mark a private sentinel so both train and validation paths
        # serialize through the same native method.
        self.extra_fields.setdefault("_cfg_opd_serialization", None)
        self.__pydantic_fields_set__.add("extra_fields")
        result = original_as_dict(self)
        result["extra_fields"].pop("_cfg_opd_serialization", None)
        present = [key for key in _TRACE_FIELDS if key in self.extra_fields]
        # Validation intentionally does not query teachers.  Training has all
        # four fields; a partial trace is always an error.
        if not present:
            return result
        if len(present) != len(_TRACE_FIELDS):
            raise RuntimeError(f"CFG-OPD rollout has a partial dual-teacher trace: {present}")
        for key in _TRACE_FIELDS:
            value = self.extra_fields.pop(key, None)
            # ``original_as_dict`` has already materialized this mapping.
            # Promote the tensor to the top-level TransferQueue field and
            # remove the stale copy, otherwise every trace is serialized
            # twice (once as a tensor and once inside a non-tensor dict).
            result["extra_fields"].pop(key, None)
            result[key] = value
        return result

    dual_teacher_hook._cfg_opd_hook = True
    AgentLoopWorker._compute_teacher_logprobs = dual_teacher_hook
    AgentLoopOutput.as_dict = dual_teacher_as_dict


class CFGOPDAgentLoop(SingleTurnAgentLoop):
    """Attach positive and negative teacher log-prob traces to each rollout.

    The base loop owns student vLLM rollout, outcome/reward handling and weight
    synchronization.  This override adds two frozen teacher requests for the
    exact sampled token sequence; downstream CFG loss consumes both traces.
    """

    def __init__(self, *args, **kwargs):
        # Hydra imports this class inside every AgentLoop Ray worker.  Install
        # the worker-local hook here as well as in the training extension.
        install_cfg_opd_agent_hooks()
        super().__init__(*args, **kwargs)
