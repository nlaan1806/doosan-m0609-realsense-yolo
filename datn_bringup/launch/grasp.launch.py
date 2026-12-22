from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("datn_bringup"), "config", "grasp.yaml")
    return LaunchDescription([
        Node(
            package="datn_grasp",
            executable="grasp_worker",
            name="datn_grasp_worker",
            output="screen",
            parameters=[cfg],
        ),
        Node(
            package="datn_grasp",
            executable="complete_vision",
            name="datn_complete_vision",
            output="screen",
            parameters=[cfg],
        ),
    ])
