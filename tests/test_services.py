import json

import pytest

from data.verifier import MathAnswerVerifier
from eval.benchmark_adapters import JSONLBenchmarkAdapter
from models.prompt_builder import PromptBuilder
from train.data_adapter import CFGOPDRLHFDataset


def test_prompt_builder_exposes_normal_prompt_and_suffix_only_mti_cue():
    builder = PromptBuilder(system_prompt="Solve accurately.")
    positive = builder.teacher_prompt("What is 2 + 2?")
    assert "OUTPUT ERROR" not in positive
    assert "What is 2 + 2?" in positive
    assert builder.mti_negative_cue() == "OUTPUT ERROR"
    with pytest.raises(RuntimeError, match="obsolete for MTI"):
        builder.teacher_prompts("What is 2 + 2?")


def test_math_verifier_accepts_boxed_and_equivalent_numbers():
    verifier = MathAnswerVerifier()
    assert verifier.is_correct("Therefore, \\boxed{4}", "4")
    assert verifier.is_correct("0.5", "\\frac{1}{2}")
    assert not verifier.is_correct("5", "4")


def test_math_verifier_handles_common_nested_latex_arithmetic():
    verifier = MathAnswerVerifier()
    assert verifier.is_correct(r"\boxed{\frac{1}{\sqrt{4}}}", "0.5")
    assert verifier.is_correct(r"\boxed{2^{3}}", "8")
    assert verifier.is_correct(r"\boxed{2\pi}", "2*pi")


def test_jsonl_adapter_normalizes_math500_rows(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"problem": "1+1", "answer": "2", "unique_id": "x"}) + "\n")
    records = list(JSONLBenchmarkAdapter(path, name="math500"))
    assert records[0].prompt == "1+1"
    assert records[0].answer == "2"
    assert records[0].identifier == "x"


def test_gsm8k_adapter_extracts_the_canonical_final_answer(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"question": "1+1", "answer": "Reasoning.\n#### 2"}) + "\n")
    record = next(iter(JSONLBenchmarkAdapter(path, name="GSM8K")))
    assert record.answer == "2"


def test_gsm8k_adapter_keeps_answers_without_a_final_marker(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"question": "1+1", "answer": "2"}) + "\n")
    record = next(iter(JSONLBenchmarkAdapter(path, name="GSM8K")))
    assert record.answer == "2"


def test_cfg_opd_dataset_wraps_string_prompts_as_chat_messages():
    messages = CFGOPDRLHFDataset._build_messages(object(), {"prompt": "1+1"}, "prompt")
    assert messages == PromptBuilder().student_messages("1+1")
