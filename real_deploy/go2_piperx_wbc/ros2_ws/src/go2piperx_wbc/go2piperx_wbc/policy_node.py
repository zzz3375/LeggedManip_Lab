from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from unitree_go.msg import LowState

from go2piperx_wbc_msgs.msg import WbcCommand, WbcStatus

from .config import load_config, section
from .core import (
    ARM_JOINT_ORDER,
    LEG_JOINT_ORDER,
    ObservationHistory,
    map_named_values,
    normalize_quaternion,
    projected_gravity,
)


class WbcPolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("wbc_policy")
        self.config_path = self.declare_parameter("config_file", "").value
        if not self.config_path:
            raise RuntimeError("config_file parameter is required")
        self.cfg = load_config(self.config_path)
        self.topics = section(self.cfg, "topics")
        self.go2_cfg = section(self.cfg, "go2")
        self.piperx_cfg = section(self.cfg, "piperx")
        self.policy_cfg = section(self.cfg, "policy")
        self.safety = section(self.cfg, "safety")

        self.model_path = str(
            self.declare_parameter("model_path", self.policy_cfg["model_path"]).value
        )
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"Policy model not found: {self.model_path}")

        self.joint_names = list(self.policy_cfg["joint_names"])
        self.default_q = np.asarray(self.policy_cfg["default_angles"], dtype=np.float64)
        self.action_scale = np.asarray(self.policy_cfg["action_scale"], dtype=np.float64)
        self.action_clip = float(self.policy_cfg.get("action_clip", 10.0))
        self.history_length = int(self.policy_cfg.get("num_hist", 3))
        self.base_ang_vel_scale = float(self.policy_cfg.get("base_ang_vel_scale", 0.2))
        self.joint_vel_scale = float(self.policy_cfg.get("joint_vel_scale", 0.05))
        self.command_limits = self.policy_cfg["command_limits"]
        self.ramp_seconds = float(self.safety.get("ramp_seconds", 2.0))
        self.lowstate_timeout = float(self.safety.get("lowstate_timeout", 0.10))
        self.piperx_timeout = float(self.safety.get("piperx_timeout", 0.10))
        self.command_timeout = float(self.safety.get("command_timeout", 0.30))

        if self.default_q.shape != (18,) or self.action_scale.shape != (18,):
            raise ValueError("default_angles and action_scale must each contain 18 entries")
        if self.joint_names != LEG_JOINT_ORDER + ARM_JOINT_ORDER:
            raise ValueError(
                "joint_names must use the training order: FR, FL, RR, RL legs followed by joint1..joint6"
            )

        self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) != 2 or (isinstance(shape[1], int) and shape[1] != 210):
            raise ValueError(f"Expected policy input [batch, 210], got {shape}")

        self.history = ObservationHistory(self.history_length)
        self.last_action = np.zeros(18, dtype=np.float32)
        self.low_q = np.zeros(12, dtype=np.float64)
        self.low_dq = np.zeros(12, dtype=np.float64)
        self.quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.base_ang_vel = np.zeros(3, dtype=np.float64)
        self.piperx_q: np.ndarray | None = None
        self.piperx_dq: np.ndarray | None = None
        self.command: WbcCommand | None = None
        self.lowstate_stamp = 0.0
        self.piperx_stamp = 0.0
        self.command_stamp = 0.0
        self.enable_requested = False
        self.armed = False
        self.ramp_start = 0.0
        self.state = "BOOT"
        self.fault = ""
        self.loop_hz = 0.0
        self.last_status_wall = 0.0
        self.tick_count = 0
        self.last_tick_count = 0

        qos_state = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_command = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.create_subscription(
            LowState, self.topics["lowstate"], self.lowstate_callback, qos_state
        )
        self.create_subscription(
            JointState,
            self.topics["piperx_joint_states"],
            self.piperx_state_callback,
            qos_state,
        )
        self.create_subscription(
            WbcCommand, self.topics["wbc_command"], self.command_callback, qos_command
        )
        self.target_legs_pub = self.create_publisher(
            JointState, self.topics["target_legs"], qos_command
        )
        self.target_arm_pub = self.create_publisher(
            JointState, self.topics["target_arm"], qos_command
        )
        self.status_pub = self.create_publisher(
            WbcStatus, self.topics["policy_status"], qos_command
        )
        self.armed_pub = self.create_publisher(Bool, self.topics["policy_armed"], qos_command)
        self.timer = self.create_timer(0.02, self.tick)

        self.get_logger().info(
            f"Loaded policy {self.model_path}, input={shape}, output={self.session.get_outputs()[0].shape}"
        )
        self.get_logger().info(
            "Safety: policy starts disarmed. Teleop must hold Shift and toggle Shift+Space."
        )

    def lowstate_callback(self, msg: LowState) -> None:
        self.lowstate_stamp = time.monotonic()
        self.quat_wxyz = np.asarray(msg.imu_state.quaternion, dtype=np.float64)
        self.base_ang_vel = np.asarray(msg.imu_state.gyroscope, dtype=np.float64)
        self.low_q[:] = [float(msg.motor_state[i].q) for i in range(12)]
        self.low_dq[:] = [float(msg.motor_state[i].dq) for i in range(12)]

    def piperx_state_callback(self, msg: JointState) -> None:
        q = map_named_values(list(msg.name), list(msg.position), ARM_JOINT_ORDER)
        if q is None:
            return
        if msg.velocity:
            dq = map_named_values(list(msg.name), list(msg.velocity), ARM_JOINT_ORDER)
        else:
            dq = np.zeros(6, dtype=np.float64)
        if dq is None:
            dq = np.zeros(6, dtype=np.float64)
        self.piperx_q = q
        self.piperx_dq = dq
        self.piperx_stamp = time.monotonic()

    def command_callback(self, msg: WbcCommand) -> None:
        self.command = msg
        self.command_stamp = time.monotonic()
        if not msg.deadman:
            self.enable_requested = False
        elif msg.enable:
            self.enable_requested = True

    def _ages(self) -> tuple[float, float, float]:
        now = time.monotonic()
        return (
            now - self.lowstate_stamp if self.lowstate_stamp else 1.0e9,
            now - self.piperx_stamp if self.piperx_stamp else 1.0e9,
            now - self.command_stamp if self.command_stamp else 1.0e9,
        )

    def _safe_command(self) -> tuple[np.ndarray, np.ndarray]:
        if self.command is None:
            return np.zeros(3), np.array([0.425, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        velocity = np.asarray(self.command.velocity, dtype=np.float64)
        pose = np.asarray(self.command.pose, dtype=np.float64)
        lim = self.command_limits
        velocity[0] = np.clip(velocity[0], lim["vx"][0], lim["vx"][1])
        velocity[1] = np.clip(velocity[1], lim["vy"][0], lim["vy"][1])
        velocity[2] = np.clip(velocity[2], lim["wz"][0], lim["wz"][1])
        pose[0] = np.clip(pose[0], lim["x"][0], lim["x"][1])
        pose[1] = np.clip(pose[1], lim["y"][0], lim["y"][1])
        pose[2] = np.clip(pose[2], lim["z"][0], lim["z"][1])
        pose[3:7] = normalize_quaternion(pose[3:7])
        return velocity, pose

    def _disarm(self, reason: str) -> None:
        if self.armed:
            self.get_logger().warn(f"Disarming policy: {reason}")
        self.armed = False
        self.enable_requested = False
        self.history.reset()
        self.last_action[:] = 0.0

    def _make_observation(self, velocity: np.ndarray, pose: np.ndarray) -> np.ndarray:
        joint_q = np.concatenate([self.low_q, self.piperx_q])
        joint_dq = np.concatenate([self.low_dq, self.piperx_dq])
        self.history.append(
            {
                "base_ang_vel": self.base_ang_vel * self.base_ang_vel_scale,
                "projected_gravity": projected_gravity(self.quat_wxyz),
                "joint_pos": joint_q - self.default_q,
                "joint_vel": joint_dq * self.joint_vel_scale,
                "actions": self.last_action,
                "velocity_commands": velocity,
                "pose_commands": pose,
            }
        )
        return np.clip(self.history.flatten(), -100.0, 100.0).astype(np.float32)

    def tick(self) -> None:
        low_age, piperx_age, command_age = self._ages()
        low_ok = low_age < self.lowstate_timeout
        piperx_ok = piperx_age < self.piperx_timeout
        command_ok = command_age < self.command_timeout
        sensors_ok = low_ok and piperx_ok

        if not command_ok:
            self._disarm("teleop command timeout")
        elif not sensors_ok:
            self._disarm("sensor timeout")

        if self.enable_requested and not self.armed:
            if command_ok and sensors_ok and self.command is not None and self.command.deadman:
                self.armed = True
                self.ramp_start = time.monotonic()
                self.history.reset()
                self.last_action[:] = 0.0
                self.get_logger().warn("Policy armed. Output ramp-in started.")
            else:
                self.state = "WAITING_SENSORS"

        target = self.default_q.copy()
        if self.armed and command_ok and sensors_ok and self.command is not None:
            velocity, pose = self._safe_command()
            obs = self._make_observation(velocity, pose)
            action = self.session.run(None, {self.input_name: obs})[0]
            action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -self.action_clip, self.action_clip)
            if action.shape != (18,):
                raise RuntimeError(f"Policy returned {action.shape}, expected (18,)")
            target = self.default_q + self.action_scale * action
            self.last_action[:] = action
            alpha = min(1.0, (time.monotonic() - self.ramp_start) / max(1.0e-3, self.ramp_seconds))
            target = self.default_q + alpha * (target - self.default_q)
            self.state = "POLICY" if alpha >= 1.0 else "RAMP_IN"
            self.fault = ""
        else:
            self.state = "HOLD" if command_ok and sensors_ok else "SAFE_HOLD"
            self.fault = "" if command_ok else "NO_TELEOP"
            target = self.default_q.copy()

        leg_msg = JointState()
        leg_msg.header.stamp = self.get_clock().now().to_msg()
        leg_msg.name = LEG_JOINT_ORDER
        leg_msg.position = target[:12].tolist()
        leg_msg.velocity = [0.0] * 12
        self.target_legs_pub.publish(leg_msg)

        arm_msg = JointState()
        arm_msg.header.stamp = leg_msg.header.stamp
        arm_msg.name = ARM_JOINT_ORDER
        arm_msg.position = target[12:].tolist()
        arm_msg.velocity = [0.0] * 6
        self.target_arm_pub.publish(arm_msg)

        armed_msg = Bool()
        armed_msg.data = bool(self.armed)
        self.armed_pub.publish(armed_msg)
        self._publish_status(low_age, piperx_age, command_age, low_ok, piperx_ok, command_ok)
        self.tick_count += 1

    def _publish_status(
        self,
        low_age: float,
        piperx_age: float,
        command_age: float,
        low_ok: bool,
        piperx_ok: bool,
        command_ok: bool,
    ) -> None:
        now = self.get_clock().now().nanoseconds * 1.0e-9
        if self.last_status_wall > 0.0:
            dt = now - self.last_status_wall
            if dt > 1.0e-6:
                measured = (self.tick_count - self.last_tick_count) / dt
                self.loop_hz = 0.9 * self.loop_hz + 0.1 * measured
        self.last_status_wall = now
        self.last_tick_count = self.tick_count

        status = WbcStatus()
        status.header.stamp = self.get_clock().now().to_msg()
        status.source = "policy"
        status.state = self.state
        status.fault = self.fault
        status.lowstate_ok = low_ok
        status.piperx_ok = piperx_ok
        status.command_ok = command_ok
        status.policy_ok = self.armed
        status.lowstate_age = float(min(low_age, 1.0e6))
        status.piperx_age = float(min(piperx_age, 1.0e6))
        status.command_age = float(min(command_age, 1.0e6))
        status.loop_hz = float(self.loop_hz)
        status.message = f"armed={self.armed} enable_requested={self.enable_requested}"
        self.status_pub.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WbcPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.armed_pub.publish(Bool(data=False))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
