from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value="/opt/go2piper/config/robot.yaml",
        description="Deployment YAML shared by all Go2-Piper nodes.",
    )
    return LaunchDescription(
        [
            config_arg,
            Node(
                package="go2piper_wbc",
                executable="go2piper_teleop",
                name="go2piper_teleop",
                output="screen",
                emulate_tty=True,
                parameters=[{"config_file": LaunchConfiguration("config_file")}],
            ),
        ]
    )
