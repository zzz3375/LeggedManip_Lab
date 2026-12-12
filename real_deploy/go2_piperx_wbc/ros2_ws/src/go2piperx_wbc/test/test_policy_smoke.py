from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from go2piperx_wbc.config import load_config
from go2piperx_wbc.core import ObservationHistory, projected_gravity, quat_from_rpy_deg


HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[6]
CONFIG = REPO_ROOT / "real_deploy/go2_piperx_wbc/config/robot.yaml"
MODEL = Path(
    os.environ.get(
        "GO2PIPERX_TEST_MODEL",
        REPO_ROOT / "mujoco/deploy/policy/go2_piper_x/wbc/policy.onnx",
    )
)


def test_config_contract() -> None:
    cfg = load_config(CONFIG)
    policy = cfg["policy"]
    assert "piperx" in cfg
    assert "piper" not in cfg
    assert len(policy["joint_names"]) == 18
    assert len(policy["default_angles"]) == 18
    assert len(policy["action_scale"]) == 18
    assert cfg["go2"]["joint_names"] == policy["joint_names"][:12]


def test_history_layout() -> None:
    history = ObservationHistory(3)
    assert history.flatten().shape == (1, 210)
    zeroth = {
        "base_ang_vel": np.zeros(3),
        "projected_gravity": np.array([0.0, 0.0, -1.0]),
        "joint_pos": np.zeros(18),
        "joint_vel": np.zeros(18),
        "actions": np.zeros(18),
        "velocity_commands": np.zeros(3),
        "pose_commands": np.array([0.425, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
    }
    history.append(zeroth)
    flat = history.flatten()
    assert np.allclose(flat[0, 15:18], [0.0, 0.0, -1.0])


def test_quaternion_helpers() -> None:
    assert np.allclose(projected_gravity([1.0, 0.0, 0.0, 0.0]), [0.0, 0.0, -1.0])
    q = quat_from_rpy_deg(0.0, 0.0, 90.0)
    assert np.isclose(np.linalg.norm(q), 1.0)
    assert np.allclose(q, [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], atol=1e-9)


def test_onnx_policy_shape() -> None:
    assert "go2_piper_x" in str(MODEL)
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    output = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 210), np.float32)})[0]
    assert output.shape == (1, 18)
    assert np.isfinite(output).all()


if __name__ == "__main__":
    test_config_contract()
    test_history_layout()
    test_quaternion_helpers()
    test_onnx_policy_shape()
    print("policy smoke tests passed")
