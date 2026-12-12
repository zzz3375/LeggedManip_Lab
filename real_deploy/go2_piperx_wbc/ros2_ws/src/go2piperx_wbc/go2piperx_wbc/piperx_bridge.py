from __future__ import annotations

import time

import numpy as np
import rclpy
from piper_msgs.srv import Enable
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from go2piperx_wbc_msgs.msg import WbcCommand, WbcStatus

from .config import load_config, section
from .core import ARM_JOINT_ORDER, map_named_values


class PiperXBridge(Node):
    def __init__(self) -> None:
        super().__init__("piperx_bridge")
        config_path = self.declare_parameter("config_file", "").value
        if not config_path:
            raise RuntimeError("config_file parameter is required")
        self.cfg = load_config(config_path)
        self.topics = section(self.cfg, "topics")
        self.piperx_cfg = section(self.cfg, "piperx")
        self.safety = section(self.cfg, "safety")

        self.rate_hz = float(self.piperx_cfg.get("target_rate_hz", 50.0))
        self.target_timeout = float(self.safety.get("piperx_target_timeout", 0.25))
        self.command_timeout = float(self.safety.get("command_timeout", 0.30))
        self.disable_after_deadman_s = float(self.piperx_cfg.get("disable_after_deadman_s", 3.0))
        self.max_joint_rate = float(self.piperx_cfg.get("max_joint_rate_rad_s", 2.0))
        self.lower = np.asarray(self.piperx_cfg["joint_lower"], dtype=np.float64)
        self.upper = np.asarray(self.piperx_cfg["joint_upper"], dtype=np.float64)
        if self.lower.shape != (6,) or self.upper.shape != (6,):
            raise ValueError("piperx joint_lower and joint_upper must have 6 entries")

        self.current_q = np.zeros(6, dtype=np.float64)
        self.current_dq = np.zeros(6, dtype=np.float64)
        self.target_q = np.zeros(6, dtype=np.float64)
        self.last_sent_q = np.zeros(6, dtype=np.float64)
        self.current_stamp = 0.0
        self.target_stamp = 0.0
        self.command_stamp = 0.0
        self.command: WbcCommand | None = None
        self.piperx_enabled = False
        self.enable_requested = False
        self.deadman_lost_at: float | None = None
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
        qos_cmd = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.create_subscription(
            JointState,
            self.topics["piperx_joint_states"],
            self.joint_state_callback,
            qos_state,
        )
        self.create_subscription(
            JointState, self.topics["target_arm"], self.target_callback, qos_cmd
        )
        self.create_subscription(
            WbcCommand, self.topics["wbc_command"], self.command_callback, qos_cmd
        )
        self.ctrl_pub = self.create_publisher(JointState, self.topics["piperx_joint_ctrl"], qos_cmd)
        self.status_pub = self.create_publisher(WbcStatus, self.topics["piperx_status"], qos_cmd)
        self.enable_client = self.create_client(Enable, self.topics["piperx_enable_service"])

        self.timer = self.create_timer(1.0 / max(1.0, self.rate_hz), self.tick)
        self.status_timer = self.create_timer(0.1, self.publish_status)
        self.get_logger().info(
            f"PiPER-X bridge ready. control={self.topics['piperx_joint_ctrl']} "
            f"enable={self.topics['piperx_enable_service']}"
        )

    def joint_state_callback(self, msg: JointState) -> None:
        q = map_named_values(list(msg.name), list(msg.position), ARM_JOINT_ORDER)
        if q is None:
            return
        dq = map_named_values(list(msg.name), list(msg.velocity), ARM_JOINT_ORDER)
        self.current_q[:] = q
        self.current_dq[:] = dq if dq is not None else 0.0
        if not np.any(self.last_sent_q):
            self.last_sent_q[:] = q
        self.current_stamp = time.monotonic()

    def target_callback(self, msg: JointState) -> None:
        q = map_named_values(list(msg.name), list(msg.position), ARM_JOINT_ORDER)
        if q is None:
            self.get_logger().warn("Arm target is missing one or more expected joint names")
            return
        self.target_q[:] = np.clip(q, self.lower, self.upper)
        self.target_stamp = time.monotonic()

    def command_callback(self, msg: WbcCommand) -> None:
        self.command = msg
        self.command_stamp = time.monotonic()
        if not msg.deadman:
            self.enable_requested = False
            if self.deadman_lost_at is None:
                self.deadman_lost_at = time.monotonic()
        else:
            self.deadman_lost_at = None
            self.enable_requested = bool(msg.enable)

    def request_enable(self, enabled: bool) -> None:
        if enabled == self.piperx_enabled:
            return
        if not self.enable_client.service_is_ready():
            if not self.enable_client.wait_for_service(timeout_sec=0.2):
                self.fault = "PIPERX_ENABLE_SERVICE_UNAVAILABLE"
                return
        request = Enable.Request()
        request.enable_request = bool(enabled)
        future = self.enable_client.call_async(request)
        future.add_done_callback(self._enable_done)

    def _enable_done(self, future) -> None:
        try:
            response = future.result()
            self.piperx_enabled = bool(response.enable_response)
            if self.piperx_enabled != self.enable_requested:
                self.fault = "PIPERX_ENABLE_STATE_MISMATCH"
            else:
                self.fault = ""
            self.get_logger().warn(f"PiPER-X enable state -> {self.piperx_enabled}")
        except Exception as exc:  # noqa: BLE001
            self.fault = f"PIPERX_ENABLE_CALL_FAILED: {exc}"
            self.get_logger().error(self.fault)

    def tick(self) -> None:
        now = time.monotonic()
        state_age = now - self.current_stamp if self.current_stamp else 1.0e9
        target_age = now - self.target_stamp if self.target_stamp else 1.0e9
        command_age = now - self.command_stamp if self.command_stamp else 1.0e9
        state_ok = state_age < 0.20
        target_ok = target_age < self.target_timeout
        command_ok = command_age < self.command_timeout
        deadman_ok = self.command is not None and self.command.deadman and command_ok

        if deadman_ok and target_ok and state_ok and self.enable_requested:
            self.request_enable(True)
            self.state = "POLICY"
        else:
            self.state = "HOLD" if self.piperx_enabled else "DISABLED"
            if self.deadman_lost_at is not None and now - self.deadman_lost_at > self.disable_after_deadman_s:
                self.request_enable(False)

        if self.piperx_enabled:
            # On deadman loss hold the measured pose; do not move to the policy hold pose.
            desired = self.target_q if (target_ok and deadman_ok) else self.current_q
            desired = np.clip(desired, self.lower, self.upper)
            max_delta = self.max_joint_rate / max(1.0, self.rate_hz)
            self.last_sent_q = np.clip(
                desired, self.last_sent_q - max_delta, self.last_sent_q + max_delta
            )
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            # The official AgileX `piper` callback expects the gripper slot when the
            # position array has seven entries. Keep it fixed at zero here.
            msg.name = ARM_JOINT_ORDER + ["gripper"]
            msg.position = self.last_sent_q.tolist() + [0.0]
            msg.velocity = [0.0] * 7
            msg.effort = [0.0] * 7
            self.ctrl_pub.publish(msg)

        self.tick_count += 1

    def publish_status(self) -> None:
        now = self.get_clock().now().nanoseconds * 1.0e-9
        if self.last_status_wall > 0.0:
            dt = now - self.last_status_wall
            if dt > 1.0e-6:
                measured = (self.tick_count - self.last_tick_count) / dt
                self.loop_hz = 0.9 * self.loop_hz + 0.1 * measured
        self.last_status_wall = now
        self.last_tick_count = self.tick_count
        state_age = time.monotonic() - self.current_stamp if self.current_stamp else 1.0e9
        target_age = time.monotonic() - self.target_stamp if self.target_stamp else 1.0e9
        command_age = time.monotonic() - self.command_stamp if self.command_stamp else 1.0e9

        status = WbcStatus()
        status.header.stamp = self.get_clock().now().to_msg()
        status.source = "piperx_bridge"
        status.state = self.state
        status.fault = self.fault
        status.lowstate_ok = False
        status.piperx_ok = state_age < 0.20
        status.command_ok = command_age < self.command_timeout
        status.policy_ok = self.piperx_enabled
        status.lowstate_age = 0.0
        status.piperx_age = float(min(state_age, 1.0e6))
        status.command_age = float(min(command_age, 1.0e6))
        status.loop_hz = float(self.loop_hz)
        status.message = (
            f"enabled={self.piperx_enabled} target_age={min(target_age, 1.0e6):.3f} "
            f"deadman={bool(self.command and self.command.deadman)}"
        )
        self.status_pub.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PiperXBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.piperx_enabled:
            node.request_enable(False)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
