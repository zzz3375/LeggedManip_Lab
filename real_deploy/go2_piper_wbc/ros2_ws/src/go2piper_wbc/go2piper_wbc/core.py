from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np


LEG_JOINT_ORDER = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
ARM_JOINT_ORDER = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
POLICY_JOINT_ORDER = LEG_JOINT_ORDER + ARM_JOINT_ORDER

OBS_TERM_SIZES = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "joint_pos": 18,
    "joint_vel": 18,
    "actions": 18,
    "velocity_commands": 3,
    "pose_commands": 7,
}


def normalize_quaternion(quat: Iterable[float]) -> np.ndarray:
    q = np.asarray(list(quat), dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion with 4 elements, got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm < 1.0e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q *= -1.0
    return q


def projected_gravity(quat_wxyz: Iterable[float]) -> np.ndarray:
    """Project world gravity into the body frame using [qw, qx, qy, qz]."""
    qw, qx, qy, qz = normalize_quaternion(quat_wxyz)
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float64,
    )


def quat_from_rpy_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    r, p, y = np.deg2rad([roll, pitch, yaw])
    cr, sr = np.cos(r / 2.0), np.sin(r / 2.0)
    cp, sp = np.cos(p / 2.0), np.sin(p / 2.0)
    cy, sy = np.cos(y / 2.0), np.sin(y / 2.0)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return normalize_quaternion(q)


def map_named_values(names: list[str], values: list[float], wanted: list[str]) -> np.ndarray | None:
    by_name = {name: float(value) for name, value in zip(names, values, strict=False)}
    if any(name not in by_name for name in wanted):
        return None
    return np.asarray([by_name[name] for name in wanted], dtype=np.float64)


class ObservationHistory:
    """Matches the training history layout: each observation term keeps 3 frames."""

    def __init__(self, history_length: int = 3) -> None:
        self.history_length = int(history_length)
        self._buffers = {
            name: deque(
                [np.zeros(size, dtype=np.float32) for _ in range(self.history_length)],
                maxlen=self.history_length,
            )
            for name, size in OBS_TERM_SIZES.items()
        }

    def reset(self) -> None:
        for name, buffer in self._buffers.items():
            buffer.clear()
            for _ in range(self.history_length):
                buffer.append(np.zeros(OBS_TERM_SIZES[name], dtype=np.float32))

    def append(self, values: dict[str, Iterable[float]]) -> None:
        for name, buffer in self._buffers.items():
            vec = np.asarray(list(values[name]), dtype=np.float32)
            if vec.shape != (OBS_TERM_SIZES[name],):
                raise ValueError(f"{name} expected {OBS_TERM_SIZES[name]} values, got {vec.shape}")
            buffer.append(vec)

    def flatten(self) -> np.ndarray:
        return np.concatenate(
            [np.concatenate(list(self._buffers[name])) for name in OBS_TERM_SIZES],
            dtype=np.float32,
        ).reshape(1, -1)
