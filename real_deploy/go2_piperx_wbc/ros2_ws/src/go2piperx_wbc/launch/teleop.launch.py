from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value="/opt/go2piperx/config/robot.yaml",
        description="Deployment YAML shared by all Go2 + PiPER-X nodes.",
    )
    return LaunchDescription(
        [
            config_arg,
            Node(
                package="go2piperx_wbc",
                executable="go2piperx_teleop",
                name="go2piperx_teleop",
                output="screen",
                emulate_tty=True,
                parameters=[{"config_file": LaunchConfiguration("config_file")}],
            ),
        ]
    )
