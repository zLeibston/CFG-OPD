import asyncio
from collections.abc import Mapping
from types import SimpleNamespace

import torch

from train.trainers.cfg_opd_agent import _TRACE_FIELDS, _compute_dual_teacher_logprobs, install_cfg_opd_agent_hooks
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput


def test_dual_teacher_fields_are_promoted_without_extra_field_duplicates():
    install_cfg_opd_agent_hooks()
    output = AgentLoopOutput(
        prompt_ids=[1],
        response_ids=[2],
        response_mask=[1],
        metrics=AgentLoopMetrics(),
        extra_fields={key: torch.ones(2, 3) for key in _TRACE_FIELDS},
    )
    serialized = output.as_dict()
    assert all(key in serialized for key in _TRACE_FIELDS)
    assert not any(key in serialized["extra_fields"] for key in _TRACE_FIELDS)


def test_dual_teacher_conditions_are_requested_concurrently():
    class BatchEncodingLike(Mapping):
        """Mapping-like tokenizer output which is intentionally not a dict."""

        def __init__(self, **values):
            self.values = values

        def __getitem__(self, key):
            return self.values[key]

        def __iter__(self):
            return iter(self.values)

        def __len__(self):
            return len(self.values)

    class Tokenizer:
        calls = []

        def apply_chat_template(self, messages, **_kwargs):
            self.calls.append(messages)
            return BatchEncodingLike(input_ids=[11, 12])

        def encode(self, _text, **_kwargs):
            return [9, 10]

    class TeacherManager:
        def __init__(self):
            self.started = set()
            self.sequence_ids = []
            self.cache_sessions = []

        async def compute_teacher_logprobs_single(self, *, sequence_ids, routing_key, request_id=None, **_kwargs):
            self.sequence_ids.append(sequence_ids)
            self.started.add(routing_key)
            self.cache_sessions.append(request_id)
            value = 1 if len(self.sequence_ids) == 1 else 2
            return torch.full((len(sequence_ids), 1), value), torch.zeros(len(sequence_ids), 1)

    class StudentManager:
        async def generate(self, **_kwargs):
            return SimpleNamespace(extra_fields={"prompt_logprobs": [[0.0], [0.0], [0.0]]})

    class Worker:
        distillation_enabled = True
        tokenizer = Tokenizer()
        teacher_server_manager = TeacherManager()
        server_manager = StudentManager()
        config = SimpleNamespace(
            data={"apply_chat_template_kwargs": {}},
            distillation={
                "cfg_opd_prompts": {
                    "negative": "OUTPUT ERROR",
                    "cache_teacher_key": "positive",
                },
                "distillation_loss": {"cfg_entropy_quantile": 0.3},
            },
        )

    async def run():
        output = AgentLoopOutput(
            prompt_ids=[1, 2],
            response_ids=[3],
            response_mask=[1],
            reward_score=0.0,
            metrics=AgentLoopMetrics(),
            extra_fields={"raw_prompt": [{"role": "system", "content": "solve"}]},
        )
        await _compute_dual_teacher_logprobs(Worker(), output, [1, 2], [3], validate=False)
        return output

    output = asyncio.run(run())
    # Normal and negative prefix requests use a stable cache session on the
    # same logical teacher pool, so vLLM can reuse normal-trace prefix blocks.
    assert Worker.teacher_server_manager.started == {"positive"}
    assert len(set(Worker.teacher_server_manager.cache_sessions)) == 1
    assert Worker.teacher_server_manager.cache_sessions[0]
    assert Worker.teacher_server_manager.sequence_ids == [[11, 12, 3], [11, 12, 9, 10, 3]]
    rendered_systems = [call[0]["content"] for call in Worker.tokenizer.calls]
    assert "solve" in rendered_systems
    assert all("OUTPUT ERROR" not in content for content in rendered_systems)
    assert torch.equal(output.extra_fields["teacher_pos_ids"], torch.ones(3, 1, dtype=torch.long))
    assert torch.equal(output.extra_fields["teacher_neg_ids"], torch.tensor([[1], [2], [1]]))
    assert torch.equal(output.extra_fields["cfg_mti_mask"], torch.tensor([False, True, False]))


def test_correct_trajectory_only_requests_the_normal_teacher():
    class Tokenizer:
        def apply_chat_template(self, _messages, **_kwargs):
            return [11, 12]

    class TeacherManager:
        def __init__(self):
            self.routes = []

        async def compute_teacher_logprobs_single(self, *, sequence_ids, routing_key, **_kwargs):
            self.routes.append(routing_key)
            return torch.ones(len(sequence_ids), 1), torch.zeros(len(sequence_ids), 1)

    class Worker:
        distillation_enabled = True
        tokenizer = Tokenizer()
        teacher_server_manager = TeacherManager()
        config = SimpleNamespace(
            data={"apply_chat_template_kwargs": {}}, distillation={"cfg_opd_prompts": {"negative": "OUTPUT ERROR"}}
        )

    async def run():
        output = AgentLoopOutput(
            prompt_ids=[1, 2], response_ids=[3], response_mask=[1], reward_score=1.0,
            metrics=AgentLoopMetrics(), extra_fields={"raw_prompt": [{"role": "system", "content": "solve"}]},
        )
        await _compute_dual_teacher_logprobs(Worker(), output, [1, 2], [3], validate=False)
        return output

    output = asyncio.run(run())
    assert Worker.teacher_server_manager.routes == ["positive"]
    assert torch.equal(output.extra_fields["teacher_pos_ids"], output.extra_fields["teacher_neg_ids"])
