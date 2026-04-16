from diffusion_turb.config.experiment import load_experiment_config


def test_load_t500_config():
    cfg = load_experiment_config("configs/t500/nt40_scale_shift.yaml")
    assert cfg.name == "nt40_scale_shift_t500"
    assert cfg.diffusion.time_steps == 500
    assert cfg.data.lead_time == 40


def test_load_baseline_configs():
    expectations = {
        "configs/baseline/nt10.yaml": 10,
        "configs/baseline/nt20.yaml": 20,
        "configs/baseline/nt40.yaml": 40,
        "configs/baseline/nt80.yaml": 80,
    }
    for path, lead_time in expectations.items():
        cfg = load_experiment_config(path)
        assert cfg.data.lead_time == lead_time
        assert cfg.diffusion.time_steps == 1000
