from __future__ import annotations

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from unitree_go.msg import LowCmd, LowState

from .config import load_config, section
from .core import ARM_JOINT_ORDER, LEG_JOINT_ORDER


class FakeGo2PiperX(Node):
    """Minimal kinematic fake used to validate the ROS graph before hardware."""

    def __init__(self) -> None:
        super().__init__("fake_go2piperx")
        config_path = self.declare_parameter("config_file", "").value
        self.cfg = load_config(config_path)
        self.topics = section(self.cfg, "topics")
        self.policy_cfg = section(self.cfg, "policy")
        self.default_q = np.asarray(self.policy_cfg["default_angles"], dtype=np.float64)
        self.leg_q = self.default_q[:12].copy()
        self.leg_dq = np.zeros(12)
        self.arm_q = self.default_q[12:].copy()
        self.arm_q_target = self.arm_q.copy()
        self.last_time = time.monotonic()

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
        self.lowstate_pub = self.create_publisher(LowState, self.topics["lowstate"], qos_state)
        self.arm_state_pub = self.create_publisher(
            JointState, self.topics["piperx_joint_states"], qos_state
        )
        self.create_subscription(LowCmd, self.topics["lowcmd"], self.lowcmd_callback, qos_cmd)
        self.create_subscription(
            JointState, self.topics["target_arm"], self.arm_target_callback, qos_cmd
        )
        self.timer = self.create_timer(0.005, self.tick)
        self.get_logger().warn("FAKE ROBOT MODE: no hardware command is sent.")

    def lowcmd_callback(self, msg: LowCmd) -> None:
        for i in range(12):
            if msg.motor_cmd[i].kp > 0.0:
                self.leg_q_target = np.asarray([msg.motor_cmd[i].q for i in range(12)])
        if not hasattr(self, "leg_q_target"):
            self.leg_q_target = self.leg_q.copy()

    def arm_target_callback(self, msg: JointState) -> None:
        values = {name: position for name, position in zip(msg.name, msg.position, strict=False)}
        if all(name in values for name in ARM_JOINT_ORDER):
            self.arm_q_target = np.asarray([values[name] for name in ARM_JOINT_ORDER])

    def tick(self) -> None:
        now = time.monotonic()
        dt = min(0.02, now - self.last_time)
        self.last_time = now
        if not hasattr(self, "leg_q_target"):
            self.leg_q_target = self.leg_q.copy()
        max_delta = 8.0 * dt
        new_leg = self.leg_q + np.clip(self.leg_q_target - self.leg_q, -max_delta, max_delta)
        self.leg_dq = (new_leg - self.leg_q) / max(dt, 1.0e-6)
        self.leg_q = new_leg
        self.arm_q += np.clip(self.arm_q_target - self.arm_q, -2.0 * dt, 2.0 * dt)

        lowstate = LowState()
        lowstate.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        lowstate.imu_state.gyroscope = [0.0, 0.0, 0.0]
        for i in range(12):
            lowstate.motor_state[i].q = float(self.leg_q[i])
            lowstate.motor_state[i].dq = float(self.leg_dq[i])
            lowstate.motor_state[i].mode = 1
        self.lowstate_pub.publish(lowstate)

        arm_state = JointState()
        arm_state.header.stamp = self.get_clock().now().to_msg()
        arm_state.name = ARM_JOINT_ORDER
        arm_state.position = self.arm_q.tolist()
        arm_state.velocity = [0.0] * 6
        arm_state.effort = [0.0] * 6
        self.arm_state_pub.publish(arm_state)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FakeGo2PiperX()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
