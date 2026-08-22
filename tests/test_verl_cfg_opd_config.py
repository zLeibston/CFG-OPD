from verl.workers.config.distillation import DistillationConfig


def test_distillation_config_accepts_cfg_opd_agent_settings():
    config = DistillationConfig(
        enabled=False,
        cfg_opd_prompts={"negative": "OUTPUT ERROR", "cache_teacher_key": "positive"},
    )
    assert config.cfg_opd_prompts["negative"] == "OUTPUT ERROR"
