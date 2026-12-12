from __future__ import annotations

import socket
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from unitree_go.msg import LowState

from .config import load_config, section
from .core import ARM_JOINT_ORDER, map_named_values


class Preflight(Node):
    def __init__(self) -> None:
        super().__init__("go2piper_preflight")
        config_path = self.declare_parameter("config_file", "").value
        self.duration = float(self.declare_parameter("duration_sec", 4.0).value)
        self.require_piper = bool(self.declare_parameter("require_piper", True).value)
        if not config_path:
            raise RuntimeError("config_file parameter is required")
        self.cfg = load_config(config_path)
        self.topics = section(self.cfg, "topics")
        self.policy_cfg = section(self.cfg, "policy")
        self.piper_cfg = section(self.cfg, "piper")
        self.low_count = 0
        self.piper_count = 0
        self.low_ok_payload = False
        self.piper_ok_payload = False
        self.start = time.monotonic()
        self.finished = False

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(LowState, self.topics["lowstate"], self.lowstate_cb, qos)
        self.create_subscription(
            JointState, self.topics["piper_joint_states"], self.piper_cb, qos
        )
        self.create_timer(0.1, self.check_done)
        self.get_logger().info(f"Preflight listening for {self.duration:.1f}s")

    def lowstate_cb(self, msg: LowState) -> None:
        self.low_count += 1
        values = [float(msg.motor_state[i].q) for i in range(12)]
        self.low_ok_payload = all(abs(value) < 1000.0 for value in values)

    def piper_cb(self, msg: JointState) -> None:
        self.piper_count += 1
        self.piper_ok_payload = (
            map_named_values(list(msg.name), list(msg.position), ARM_JOINT_ORDER) is not None
        )

    def check_done(self) -> None:
        if time.monotonic() - self.start < self.duration:
            return
        interfaces = {name for _, name in socket.if_nameindex()}
        can_port = self.piper_cfg.get("can_port", "can")
        can_ok = can_port in interfaces
        model_ok = Path(self.policy_cfg["model_path"]).is_file()
        go2_ok = self.low_count > 0 and self.low_ok_payload
        piper_ok = self.piper_count > 0 and self.piper_ok_payload
        passed = go2_ok and model_ok and can_ok and (piper_ok or not self.require_piper)
        print("", flush=True)
        print("=== Go2-Piper preflight ===", flush=True)
        print(f"policy_model : {'PASS' if model_ok else 'FAIL'} {self.policy_cfg['model_path']}", flush=True)
        print(f"lowstate     : {'PASS' if go2_ok else 'FAIL'} msgs={self.low_count} topic={self.topics['lowstate']}", flush=True)
        print(f"piper_state  : {'PASS' if piper_ok else 'FAIL'} msgs={self.piper_count} topic={self.topics['piper_joint_states']}", flush=True)
        print(f"can_interface: {'PASS' if can_ok else 'FAIL'} {can_port} interfaces={sorted(interfaces)}", flush=True)
        print(f"RESULT       : {'PASS' if passed else 'FAIL'}", flush=True)
        self.ok = passed
        self.finished = True
        rclpy.shutdown()


def main(args=None) -> int:
    rclpy.init(args=args)
    node = Preflight()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        ok = bool(getattr(node, "ok", False))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
