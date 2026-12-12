from __future__ import annotations

import threading
import time

import numpy as np
import rclpy
from pynput import keyboard
from rclpy.node import Node

from go2piperx_wbc_msgs.msg import WbcCommand

from .config import load_config, section
from .core import quat_from_rpy_deg


HELP_TEXT = r"""
Go2 + PiPER-X WBC teleop
  Hold SHIFT to enable keyboard input (deadman).
  SHIFT+SPACE        arm / disarm policy
  SHIFT+W/S          forward / backward velocity
  SHIFT+A/D          left / right velocity
  SHIFT+Q/E          yaw left / right
  SHIFT+I/K          arm target X +/- (link0 frame)
  SHIFT+J/L          arm target Y +/- (link0 frame)
  SHIFT+U/O          arm target Z +/- (world frame)
  SHIFT+1/2,3/4,5/6  roll / pitch / yaw +/-
  SHIFT+R            reset command
  SHIFT+BACKSPACE    emergency disarm
  ESC                exit teleop
Releasing SHIFT disarms the policy and zeros velocity.
"""

SHIFTED_DIGITS = {"!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6"}


class KeyboardTeleop(Node):
    def __init__(self) -> None:
        super().__init__("go2piperx_teleop")
        config_path = self.declare_parameter("config_file", "").value
        if not config_path:
            raise RuntimeError("config_file parameter is required")
        self.cfg = load_config(config_path)
        self.topics = section(self.cfg, "topics")
        self.teleop_cfg = section(self.cfg, "teleop")

        self.publish_hz = float(self.teleop_cfg.get("publish_hz", 20.0))
        self.velocity_step = float(self.teleop_cfg.get("velocity_step", 0.01))
        self.position_step = float(self.teleop_cfg.get("position_step", 0.005))
        self.rpy_step_deg = float(self.teleop_cfg.get("rpy_step_deg", 2.0))
        self.velocity_limits = self.teleop_cfg["velocity_limits"]
        self.position_limits = self.teleop_cfg["position_limits"]
        self.rpy_limits = self.teleop_cfg["rpy_limits_deg"]
        self.initial_pose = list(self.teleop_cfg.get("initial_pose", [0.425, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]))

        self.velocity = np.zeros(3, dtype=np.float64)
        self.position = np.asarray(self.initial_pose[:3], dtype=np.float64)
        self.rpy_deg = np.zeros(3, dtype=np.float64)
        self.pose = np.asarray(self.initial_pose, dtype=np.float64)
        self.enable = False
        self.sequence = 0

        self.pressed: set[str] = set()
        self.consumed: set[str] = set()
        self.shift_held = False
        self.running = True
        self.lock = threading.Lock()
        self.last_update = time.monotonic()
        self.last_publish = 0.0

        self.publisher = self.create_publisher(WbcCommand, self.topics["wbc_command"], 5)
        self.publish_timer = self.create_timer(1.0 / max(1.0, self.publish_hz), self.publish_command)
        self.update_timer = self.create_timer(0.02, self.update_command)

        print(HELP_TEXT, flush=True)
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.daemon = True
        self.listener.start()
        self.get_logger().warn("Teleop starts disarmed. Hold Shift and press Shift+Space to arm.")

    @staticmethod
    def normalize_key(key) -> str | None:
        try:
            char = key.char
        except AttributeError:
            return None
        if char is None:
            return None
        char = char.lower()
        return SHIFTED_DIGITS.get(char, char)

    def on_press(self, key) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.shift_held = True
            return
        if key == keyboard.Key.esc:
            self.running = False
            self.enable = False
            return False
        if key == keyboard.Key.backspace:
            if self.shift_held:
                self.enable = False
                self.get_logger().warn("Emergency disarm requested.")
            return
        char = self.normalize_key(key)
        if char is None:
            return
        with self.lock:
            self.pressed.add(char)
            if char == " " and self.shift_held and " " not in self.consumed:
                self.enable = not self.enable
                self.consumed.add(" ")
                self.get_logger().warn(f"Policy enable toggled to {self.enable}")
            elif char == "r" and self.shift_held and "r" not in self.consumed:
                self.reset_command()
                self.consumed.add("r")

    def on_release(self, key) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.shift_held = False
            self.enable = False
            self.velocity[:] = 0.0
            return
        char = self.normalize_key(key)
        if char is None:
            return
        with self.lock:
            self.pressed.discard(char)
            self.consumed.discard(char)

    def reset_command(self) -> None:
        self.velocity[:] = 0.0
        self.position[:] = self.initial_pose[:3]
        self.rpy_deg[:] = 0.0
        self.pose[:] = self.initial_pose

    def update_command(self) -> None:
        now = time.monotonic()
        dt = min(0.10, max(0.0, now - self.last_update))
        self.last_update = now
        with self.lock:
            keys = set(self.pressed)
        active = self.shift_held
        if not active:
            self.velocity[:] = 0.0
            return

        for index, (positive, negative, limits) in enumerate(
            [
                ("w", "s", self.velocity_limits["vx"]),
                ("a", "d", self.velocity_limits["vy"]),
                ("q", "e", self.velocity_limits["wz"]),
            ]
        ):
            delta = 0.0
            if positive in keys:
                delta += self.velocity_step * dt * 10.0
            if negative in keys:
                delta -= self.velocity_step * dt * 10.0
            self.velocity[index] = float(np.clip(self.velocity[index] + delta, limits[0], limits[1]))

        for index, (positive, negative) in enumerate([("i", "k"), ("j", "l"), ("u", "o")]):
            delta = 0.0
            if positive in keys:
                delta += self.position_step * dt * 10.0
            if negative in keys:
                delta -= self.position_step * dt * 10.0
            limits = self.position_limits[["x", "y", "z"][index]]
            self.position[index] = float(np.clip(self.position[index] + delta, limits[0], limits[1]))

        for index, (positive, negative) in enumerate([("1", "2"), ("3", "4"), ("5", "6")]):
            with self.lock:
                if positive in keys and positive not in self.consumed:
                    limit = self.rpy_limits[["roll", "pitch", "yaw"][index]]
                    self.rpy_deg[index] = np.clip(self.rpy_deg[index] - self.rpy_step_deg, limit[0], limit[1])
                    self.consumed.add(positive)
                if negative in keys and negative not in self.consumed:
                    limit = self.rpy_limits[["roll", "pitch", "yaw"][index]]
                    self.rpy_deg[index] = np.clip(self.rpy_deg[index] + self.rpy_step_deg, limit[0], limit[1])
                    self.consumed.add(negative)

        quat = quat_from_rpy_deg(*self.rpy_deg)
        self.pose[:3] = self.position
        self.pose[3:] = quat

    def publish_command(self) -> None:
        msg = WbcCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.seq = self.sequence
        msg.velocity = self.velocity.astype(np.float32).tolist()
        msg.pose = self.pose.astype(np.float32).tolist()
        msg.deadman = bool(self.shift_held)
        msg.enable = bool(self.enable and self.shift_held)
        self.publisher.publish(msg)
        self.sequence += 1
        if not self.running:
            raise KeyboardInterrupt


def main(args=None) -> None:
    rclpy.init(args=args)
    node = KeyboardTeleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.listener.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
