from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="datn_robot",
            executable="robot_target_v2",
            name="datn_robot_target_v2",
            output="screen",
        )
    ])
