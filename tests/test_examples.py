import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# script name -> (state size, measurement size)
SCRIPTS = {
    "01_weight_tracking": (1, 1),
    "02_position_1d": (1, 1),
    "03_position_velocity_1d": (2, 1),
    "04_position_velocity_acceleration_1d": (3, 1),
    "05_process_noise_1d": (3, 1),
    "06_process_noise_2d": (6, 2),
    "07_process_noise_3d": (9, 3),
    "08_control_input_1d": (3, 1),
    "09_control_input_2d": (6, 2),
    "10_control_input_3d": (9, 3),
    "11_projectile_2d": (6, 2),
    "12_projectile_3d": (9, 3),
}


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def position_columns(n, m):
    """Each axis stores [position, velocity, ...] next to each other."""
    return list(range(0, n, n // m))


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


@pytest.mark.parametrize("name", SCRIPTS)
def test_run_returns_one_row_per_step(name):
    n, m = SCRIPTS[name]
    result = load(name).run(seed=0)
    steps = len(result["truth"])
    assert result["truth"].shape == (steps, n)
    assert result["estimates"].shape == (steps, n)
    assert result["measurements"].shape == (steps, m)


@pytest.mark.parametrize("name", SCRIPTS)
def test_estimate_is_closer_to_truth_than_the_sensor(name):
    n, m = SCRIPTS[name]
    run = load(name).run
    for seed in range(10):
        result = run(seed=seed)
        columns = position_columns(n, m)
        truth = result["truth"][:, columns]
        filtered = rmse(result["estimates"][:, columns], truth)
        raw = rmse(result["measurements"], truth)
        assert filtered < raw, f"seed {seed}: {filtered:.3f} >= {raw:.3f}"


@pytest.mark.parametrize("name", ["11_projectile_2d", "12_projectile_3d"])
def test_projectile_estimate_beats_the_sensor_from_launch(name):
    """The initial guess is far from the launch velocity and gravity."""
    run = load(name).run
    for seed in range(10):
        result = run(seed=seed)
        truth = result["truth"][:20, ::3]
        filtered = rmse(result["estimates"][:20, ::3], truth)
        raw = rmse(result["measurements"][:20], truth)
        assert filtered < raw, f"seed {seed}: {filtered:.3f} >= {raw:.3f}"


@pytest.mark.parametrize("name", SCRIPTS)
def test_runs_as_standalone_script_from_any_directory(name, tmp_path):
    done = subprocess.run(
        [sys.executable, str(EXAMPLES / f"{name}.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "RMSE" in done.stdout
