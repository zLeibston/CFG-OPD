from data.prepare_cfg_opd import normalize_record


def test_normalize_record_keeps_verl_prompt_and_ground_truth():
    row = normalize_record({"prompt": "Solve x", "solution": "42", "data_source": "dapo"})
    assert row == {"prompt": "Solve x", "ground_truth": "42", "data_source": "dapo"}
