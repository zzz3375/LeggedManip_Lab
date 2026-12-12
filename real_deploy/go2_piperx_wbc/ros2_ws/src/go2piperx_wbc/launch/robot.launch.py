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
        default_value="/opt/go2piperx/config/robot.yaml",
        description="Deployment YAML shared by all Go2 + PiPER-X nodes.",
    )
    output_mode_arg = DeclareLaunchArgument(
        "go2_output_mode",
        default_value=os.environ.get("GO2_OUTPUT_MODE", "readonly"),
        description="Unitree bridge mode: readonly, damping, or policy.",
    )
    start_piperx_arg = DeclareLaunchArgument(
        "start_piperx", default_value="true", description="Start the AgileX PiPER-X ROS 2 driver."
    )
    start_fake_arg = DeclareLaunchArgument(
        "start_fake", default_value="false", description="Start the fake Go2 + PiPER-X instead of hardware."
    )
    start_policy_arg = DeclareLaunchArgument(
        "start_policy", default_value="true", description="Start the ONNX policy node."
    )
    start_piperx_bridge_arg = DeclareLaunchArgument(
        "start_piperx_bridge", default_value="true", description="Start the policy-to-PiPER-X bridge."
    )

    config_file = LaunchConfiguration("config_file")
    output_mode = LaunchConfiguration("go2_output_mode")

    bootstrap_config = os.environ.get(
        "GO2PIPERX_BOOTSTRAP_CONFIG", "/opt/go2piperx/config/robot.yaml"
    )
    with open(bootstrap_config, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    topics = cfg["topics"]
    go2 = cfg["go2"]

    go2_lowlevel_adapter = Node(
        package="go2piperx_io",
        executable="go2_lowlevel_adapter",
        name="go2_lowlevel_adapter",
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
    # bridge intentionally uses /piperx/joint_ctrl_single.
    piperx_driver = Node(
        package="piper",
        executable="piper_single_ctrl",
        name="piperx_ctrl_single_node",
        namespace="piperx",
        output="screen",
        ros_arguments=["--log-level", "warn"],
        parameters=[
            {
                "can_port": cfg["piperx"]["can_port"],
                "auto_enable": False,
                "gripper_exist": bool(cfg["piperx"].get("gripper_exist", False)),
                "gripper_val_mutiple": 1,
            }
        ],
        condition=IfCondition(LaunchConfiguration("start_piperx")),
    )

    fake_robot = Node(
        package="go2piperx_wbc",
        executable="fake_robot",
        name="fake_go2piperx",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_fake")),
    )

    policy_node = Node(
        package="go2piperx_wbc",
        executable="wbc_policy",
        name="wbc_policy",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_policy")),
    )

    piperx_bridge = Node(
        package="go2piperx_wbc",
        executable="piperx_bridge",
        name="piperx_bridge",
        output="screen",
        parameters=[{"config_file": config_file}],
        condition=IfCondition(LaunchConfiguration("start_piperx_bridge")),
    )

    return LaunchDescription(
        [
            config_arg,
            output_mode_arg,
            start_piperx_arg,
            start_fake_arg,
            start_policy_arg,
            start_piperx_bridge_arg,
            go2_lowlevel_adapter,
            piperx_driver,
            fake_robot,
            policy_node,
            piperx_bridge,
        ]
    )
