"""ROS2 launch file for BASENJI event-based UAV detection node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="auto",
                              description="Compute backend: auto|cuda|mlx|cpu"),
        DeclareLaunchArgument("config", default_value="configs/default.toml",
                              description="Path to BASENJI TOML config"),
        DeclareLaunchArgument("rate_hz", default_value="10.0",
                              description="Targetness publish rate in Hz"),

        Node(
            package="anima_basenji",
            executable="basenji_node",
            name="basenji_node",
            output="screen",
            parameters=[{
                "backend": LaunchConfiguration("backend"),
                "config": LaunchConfiguration("config"),
                "rate_hz": LaunchConfiguration("rate_hz"),
            }],
            remappings=[
                ("/basenji/targetness", "/basenji/targetness"),
                ("/basenji/status", "/basenji/status"),
            ],
        ),
    ])
