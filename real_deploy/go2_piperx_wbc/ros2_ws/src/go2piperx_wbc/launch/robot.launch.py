from __future__ import annotations

import os

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value="/opt/go2piper/config/robot.yaml",
        description="Deployment YAML shared by all Go2-Piper nodes.",
    )
    output_mode_arg = DeclareLaunchArgument(
        "go2_output_mode",
        default_value=os.environ.get("GO2_OUTPUT_MODE", "readonly"),
        description="Unitree bridge mode: readonly, damping, or policy.",
    )
    start_piper_arg = DeclareLaunchArgument(
        "start_piper", default_value="true", description="Start the AgileX Piper ROS 2 driver."
    )
    start_fake_arg = DeclareLaunchArgument(
        "start_fake", default_value="false", description="Start the fake Go2-Piper instead of hardware."
    )
    start_policy_arg = DeclareLaunchArgument(
        "start_policy", default_value="true", description="Start the ONNX policy node."
    )
    start_piper_bridge_arg = DeclareLaunchArgument(
        "start_piper_bridge", default_value="true", description="Start the policy-to-Piper bridge."
    )

    config_file = LaunchConfiguration("config_file")
    output_mode = LaunchConfiguration("go2_output_mode")

    bootstrap_config = os.environ.get(
        "GO2PIPER_BOOTSTRAP_CONFIG", "/opt/go2piper/config/robot.yaml"
    )
    with open(bootstrap_config, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    topics = cfg["topics"]
    go2 = cfg["go2"]

    go2_bridge = Node(
        package="go2piper_io",
        executable="go2_bridge",
        name="go2_bridge",
        output="screen",
        parameters=[
            {
                "output_mode": output_mode,
                "lowstate_topic": topics["lowstate"],
                "lowcmd_topic": topics["lowcmd"],
                "target_topic": topics["target_legs"],
                "status_topic": topics["go2_status"],
                "armed_topic": topics["policy_armed"],
                "lowcmd_rate_hz": float(go2.get("lowcmd_rate_hz", 200.0)),
                "target_timeout": float(cfg["safety"].get("go2_target_timeout", 0.25)),
                "lowstate_timeout": float(cfg["safety"].get("lowstate_timeout", 0.10)),
                "max_joint_rate_rad_s": float(go2.get("max_joint_rate_rad_s", 8.0)),
                "damping_kd": float(go2.get("damping_kd", 2.0)),
                "joint_names": go2["joint_names"],
                "kps": go2["kps"],
                "kds": go2["kds"],
                "default_angles": go2["default_angles"],
                "joint_lower": go2["joint_lower"],
                "joint_upper": go2["joint_upper"],
            }
        ],
    )

    # Start the vendored official driver directly instead of its launch file:
    # the vendor launch remaps joint_ctrl_single to /joint_states, while our
    # bridge intentionally uses /piper/joint_ctrl_single.
    piper_driver = Node(
        package="piper",
        executable="piper_single_ctrl",
        name="piper_ctrl_single_node",
        namespace="piper",
        output="screen",
        ros_arguments=["--log-level", "warn"],
        parameters=[
            {
                "can_port": cfg["piper"]["can_port"],
                "auto_enable": False,
                "gripper_exist": bool(cfg["piper"].get("gripper_exist", False)),
                "gripper_val_mutiple": 1,
            }
        ],
        condition=IfCondition(LaunchConfiguration("start_piper")),
    )

    fake_robot = Node(
        package="go2piper_wbc",
        executable="fake_robot",
        name="fake_go2piper",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_fake")),
    )

    policy_node = Node(
        package="go2piper_wbc",
        executable="wbc_policy",
        name="wbc_policy",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_policy")),
    )

    piper_bridge = Node(
        package="go2piper_wbc",
        executable="piper_bridge",
        name="piper_bridge",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_piper_bridge")),
    )

    return LaunchDescription(
        [
            config_arg,
            output_mode_arg,
            start_piper_arg,
            start_fake_arg,
            start_policy_arg,
            start_piper_bridge_arg,
            go2_bridge,
            piper_driver,
            fake_robot,
            policy_node,
            piper_bridge,
        ]
    )
