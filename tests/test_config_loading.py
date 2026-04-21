from diffusion_turb.config.experiment import ModelConfig, load_experiment_config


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


def test_load_t500_configs():
    expectations = {
        "configs/t500/nt10.yaml": 10,
        "configs/t500/nt20.yaml": 20,
        "configs/t500/nt40.yaml": 40,
        "configs/t500/nt80.yaml": 80,
        "configs/t500/nt120.yaml": 120,
        "configs/t500/nt160.yaml": 160,
    }
    for path, lead_time in expectations.items():
        cfg = load_experiment_config(path)
        assert cfg.data.lead_time == lead_time
        assert cfg.diffusion.time_steps == 500


def test_load_smoke_configs():
    expectations = {
        "configs/smoke/baseline_nt10.yaml": (1000, 4, 2),
        "configs/smoke/t500_nt10.yaml": (500, 4, 2),
    }
    for path, (steps, train_count, test_count) in expectations.items():
        cfg = load_experiment_config(path)
        assert cfg.diffusion.time_steps == steps
        assert cfg.data.train_count == train_count
        assert cfg.data.test_count == test_count


def test_model_config_default_time_conditioning():
    assert ModelConfig().time_conditioning == "scale_shift"


def test_model_config_shift_time_conditioning():
    cfg = ModelConfig(time_conditioning="shift")
    assert cfg.time_conditioning == "shift"


def test_baseline_configs_use_shift_time_conditioning():
    for path in (
        "configs/baseline/nt10.yaml",
        "configs/baseline/nt20.yaml",
        "configs/baseline/nt40.yaml",
        "configs/baseline/nt80.yaml",
    ):
        cfg = load_experiment_config(path)
        assert cfg.model.time_conditioning == "shift", path


def test_t500_configs_use_shift_time_conditioning():
    for path in (
        "configs/t500/nt10.yaml",
        "configs/t500/nt20.yaml",
        "configs/t500/nt40.yaml",
        "configs/t500/nt80.yaml",
        "configs/t500/nt120.yaml",
        "configs/t500/nt160.yaml",
    ):
        cfg = load_experiment_config(path)
        assert cfg.model.time_conditioning == "shift", path


def test_t500_scale_shift_config_stays_on_default():
    path = "configs/t500/nt40_scale_shift.yaml"
    cfg = load_experiment_config(path)
    assert cfg.model.time_conditioning == "scale_shift", path
