from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "topic",
            default_value="/robot_v2/target",
        ),
        DeclareLaunchArgument(
            "desired_mm",
            default_value="100",
        ),
        DeclareLaunchArgument(
            "minimum_mm",
            default_value="15",
        ),
        DeclareLaunchArgument(
            "reserve_mm",
            default_value="2.5",
        ),
        DeclareLaunchArgument(
            "shrink_ratio",
            default_value="0.75",
        ),
        DeclareLaunchArgument(
            "speed_percent",
            default_value="8",
        ),
        DeclareLaunchArgument(
            "max_completed",
            default_value="0",
        ),

        Node(
            package="datn_robot",
            executable="continuous_sim_pick_runtime",
            output="screen",
            arguments=[
                "--topic",
                LaunchConfiguration("topic"),
                "--desired-mm",
                LaunchConfiguration("desired_mm"),
                "--minimum-mm",
                LaunchConfiguration("minimum_mm"),
                "--reserve-mm",
                LaunchConfiguration("reserve_mm"),
                "--shrink-ratio",
                LaunchConfiguration("shrink_ratio"),
                "--speed-percent",
                LaunchConfiguration("speed_percent"),
                "--max-completed",
                LaunchConfiguration("max_completed"),
            ],
        ),
    ])
